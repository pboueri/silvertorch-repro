"""SilverTorch serving components, expressed as ``nn.Module`` layers.

This is the paper's "Index as Model": ANN search and feature filtering are not
external services but *layers of the served model*, with their index data held
as **registered buffers** (so they live in ``state_dict``, move with
``.to(device)``, and serialize as part of the model snapshot).

Each layer's tensor core is written to be ``torch.jit.script``-able. Operations
that need Python (string hashing, formula parsing) live in builders / the
request-prep facade, never inside the traced forward.

Layers:
  * ``BloomIndexLayer``  — per-item bit signatures + AND-of-OR match
  * ``ANNLayer``         — IVF routing (centroids + cluster lists), probe/gather
  * ``OverArchLayer``    — per-task learned-similarity MLPs
  * ``ValueModelLayer``  — linear multi-task score aggregation
"""

from __future__ import annotations

import hashlib
from typing import List

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig


# --------------------------------------------------------------------------- #
# Bloom index
# --------------------------------------------------------------------------- #
def bloom_bit_positions(token: str, bits: int, hashes: int) -> list[int]:
    d = hashlib.md5(token.encode("utf-8")).digest()
    h1 = int.from_bytes(d[:8], "little")
    h2 = int.from_bytes(d[8:], "little") | 1  # odd h2 → good distribution
    return [(h1 + i * h2) % bits for i in range(hashes)]


class BloomIndexLayer(nn.Module):
    """Feature filtering as bit-signature matching (buffer: ``signatures``)."""

    def __init__(self, num_items: int, bits: int, hashes: int):
        super().__init__()
        self.bits = bits
        self.hashes = hashes
        self.words = (bits + 63) // 64
        self.register_buffer(
            "signatures", torch.zeros((num_items, self.words), dtype=torch.int64)
        )

    # ---- builders (eager / Python) ----
    @torch.jit.ignore
    def fill_from_features(self, item_features: list[list[str]]) -> None:
        sig = np.zeros((self.signatures.shape[0], self.words), dtype=np.uint64)
        for i, toks in enumerate(item_features):
            for tok in toks:
                for pos in bloom_bit_positions(tok, self.bits, self.hashes):
                    w, b = divmod(pos, 64)
                    sig[i, w] |= np.uint64(1) << np.uint64(b)
        self.signatures.copy_(torch.from_numpy(sig.view(np.int64)))

    @torch.jit.ignore
    def token_bits(self, token: str) -> torch.Tensor:
        qb = np.zeros(self.words, dtype=np.uint64)
        for pos in bloom_bit_positions(token, self.bits, self.hashes):
            w, b = divmod(pos, 64)
            qb[w] |= np.uint64(1) << np.uint64(b)
        return torch.from_numpy(qb.view(np.int64)).to(self.signatures.device)

    # ---- scriptable core ----
    def match_groups(self, groups: List[torch.Tensor], item_ids: torch.Tensor) -> torch.Tensor:
        """AND-of-OR match. ``groups[g]`` is a (terms_g, W) tensor of query
        signatures; an item matches a group if it contains ANY term (OR), and
        must match every group (AND). Returns a bool mask aligned to item_ids."""
        sig = self.signatures.index_select(0, item_ids)  # (M, W)
        keep = torch.ones(item_ids.shape[0], dtype=torch.bool, device=item_ids.device)
        for g in groups:
            grp = torch.zeros(item_ids.shape[0], dtype=torch.bool, device=item_ids.device)
            for ti in range(g.shape[0]):
                qb = g[ti]
                m = ((sig & qb) == qb).all(dim=1)
                grp = grp | m
            keep = keep & grp
        return keep


# --------------------------------------------------------------------------- #
# ANN (IVF routing)
# --------------------------------------------------------------------------- #
class ANNLayer(nn.Module):
    """IVF routing: centroids + per-cluster item lists. Scoring uses the
    model-level Int8 ``codes`` cache (passed in), so the main and fresh indexes
    share one quantized embedding table."""

    def __init__(self, num_clusters: int, dim: int, num_active: int):
        super().__init__()
        self.dim = dim
        self.register_buffer("centroids", torch.zeros((num_clusters, dim), dtype=torch.float32))
        self.register_buffer("cluster_items", torch.zeros(num_active, dtype=torch.int64))
        self.register_buffer("cluster_offsets", torch.zeros(num_clusters + 1, dtype=torch.int64))

    def probe(self, query: torch.Tensor, n_probe: int) -> torch.Tensor:
        c = self.centroids.shape[0]
        if c == 0:
            return torch.zeros(0, dtype=torch.int64, device=query.device)
        sims = self.centroids.matmul(query)
        k = n_probe if n_probe < c else c
        return torch.topk(sims, k).indices

    def gather(self, probe_ids: torch.Tensor) -> torch.Tensor:
        """Concatenate the item ids of the probed clusters — fully vectorized.

        The earlier version looped in Python calling ``int(tensor)`` per cluster,
        which forces a device→host sync each iteration (~3·n_probe stalls) and
        dominates latency on GPU/MPS. This builds the gathered index with
        ``repeat_interleave`` + ``arange`` so the whole op stays on-device (a
        single sync to size the output).
        """
        device = self.cluster_items.device
        if probe_ids.numel() == 0:
            return torch.zeros(0, dtype=torch.int64, device=device)
        starts = self.cluster_offsets.index_select(0, probe_ids)              # (P,)
        lengths = self.cluster_offsets.index_select(0, probe_ids + 1) - starts  # (P,)
        total = int(lengths.sum())
        if total == 0:
            return torch.zeros(0, dtype=torch.int64, device=device)
        p = probe_ids.shape[0]
        seg = torch.repeat_interleave(torch.arange(p, device=device), lengths)  # (total,)
        seg_start = torch.zeros(p, dtype=torch.int64, device=device)
        if p > 1:
            seg_start[1:] = torch.cumsum(lengths, 0)[:-1]
        local = torch.arange(total, device=device) - seg_start.index_select(0, seg)
        gidx = starts.index_select(0, seg) + local
        return self.cluster_items.index_select(0, gidx)


# --------------------------------------------------------------------------- #
# OverArch (learned similarity)
# --------------------------------------------------------------------------- #
class OverArchLayer(nn.Module):
    """Per-task MLP over ``[u, v, u*v]`` (ModuleList → scriptable iteration)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_tasks = len(cfg.tasks)
        in_dim = cfg.emb_dim * 3
        heads: list[nn.Module] = []
        for _ in range(self.num_tasks):
            layers: list[nn.Module] = []
            d = in_dim
            for h in cfg.overarch_hidden:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            layers.append(nn.Linear(d, 1))
            heads.append(nn.Sequential(*layers))
        self.heads = nn.ModuleList(heads)

    @torch.jit.ignore
    def score(self, u: torch.Tensor, v: torch.Tensor, task_id: int) -> torch.Tensor:
        """Eager scoring for arbitrary broadcasted shapes (used in training)."""
        feats = torch.cat([u, v, u * v], dim=-1)
        return self.heads[task_id](feats).squeeze(-1)

    def score_all_tasks(
        self, u_all: torch.Tensor, item_cache: torch.Tensor, cand: torch.Tensor
    ) -> torch.Tensor:
        """``u_all``: (T, D), returns per-task scores (T, M) over candidates."""
        v = item_cache.index_select(0, cand)  # (M, D)
        m = v.shape[0]
        d = v.shape[1]
        outs: List[torch.Tensor] = []
        ti = 0
        for head in self.heads:
            u = u_all[ti]
            u_exp = u.unsqueeze(0).expand(m, d)
            feats = torch.cat([u_exp, v, u_exp * v], dim=1)
            outs.append(head(feats).squeeze(1))
            ti = ti + 1
        return torch.stack(outs, dim=0)


# --------------------------------------------------------------------------- #
# Value model (multi-task aggregation)
# --------------------------------------------------------------------------- #
class ValueModelLayer(nn.Module):
    """Linear composite: ``weights · per_task_scores``. Weights are a buffer so
    business objectives are part of the published model. Non-linear formulas
    fall back to the eager ``ValueModel`` in the request facade."""

    def __init__(self, num_tasks: int):
        super().__init__()
        self.register_buffer("weights", torch.ones(num_tasks, dtype=torch.float32))

    def aggregate(self, task_scores: torch.Tensor) -> torch.Tensor:
        # weights: (T,), task_scores: (T, M) -> (M,)
        return self.weights.matmul(task_scores)
