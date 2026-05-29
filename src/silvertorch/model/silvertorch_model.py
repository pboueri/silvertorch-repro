"""The unified SilverTorch model — "the retrieval flow is no different from a
forward function execution of tensor operators" (paper §3).

``RetrievalCore`` is a single ``nn.Module`` whose ``forward`` *is* the retrieval
pipeline (User Tower → co-designed ANN+Bloom → merge main/fresh → OverArch →
Value Model → global top-k), with all index data as registered buffers. Its
forward is ``torch.jit.script``-able.

``SilverTorchModel`` wraps the core with item metadata and an eager request
facade (``recommend``) that turns a filter dict into Bloom query-bit tensors and
maps ids back to titles — the Python bits that can't live in a traced graph.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from ..config import IndexConfig, ModelConfig
from .layers import ANNLayer, BloomIndexLayer, OverArchLayer, ValueModelLayer
from .two_tower import UserTower


@dataclass
class Recommendation:
    item_id: str
    title: str
    score: float
    features: list[str]
    source: str  # "main" or "fresh"


# --------------------------------------------------------------------------- #
# Linear Value Model parsing
# --------------------------------------------------------------------------- #
def linear_coeffs(formula: str, tasks: list[str]) -> list[float] | None:
    """If ``formula`` is a linear blend of the task variables with ~zero
    constant, return its per-task coefficients (in ``tasks`` order); else None."""
    _BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv}
    _UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}

    def ev(node, env: dict[str, float]) -> float:
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](ev(node.left, env), ev(node.right, env))
        if isinstance(node, ast.UnaryOp):
            return _UN[type(node.op)](ev(node.operand, env))
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(node.id)
            return env[node.id]
        raise ValueError("unsupported")

    try:
        tree = ast.parse(formula, mode="eval").body
        zero = {t: 0.0 for t in tasks}
        const = ev(tree, zero)
        coeffs = []
        for t in tasks:
            e = dict(zero)
            e[t] = 1.0
            coeffs.append(ev(tree, e) - const)
        # verify linearity: per-axis scaling AND pairwise additivity (rejects
        # cross-terms like love*engage), plus ~zero constant.
        for i, t in enumerate(tasks):
            e = dict(zero)
            e[t] = 2.0
            if abs(ev(tree, e) - (2 * coeffs[i] + const)) > 1e-6:
                return None
        for i in range(len(tasks)):
            for j in range(i + 1, len(tasks)):
                e = dict(zero)
                e[tasks[i]] = 1.0
                e[tasks[j]] = 1.0
                if abs(ev(tree, e) - (coeffs[i] + coeffs[j] + const)) > 1e-6:
                    return None
        if abs(const) > 1e-6:
            return None
        return coeffs
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Scriptable retrieval core
# --------------------------------------------------------------------------- #
class RetrievalCore(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        cfg: ModelConfig,
        num_clusters: int,
        num_active: int,
        num_fresh_clusters: int,
        num_fresh: int,
        bloom_bits: int,
        bloom_hashes: int,
    ):
        super().__init__()
        self.num_tasks = len(cfg.tasks)
        d = cfg.emb_dim
        self.user_tower = UserTower(num_users, d, self.num_tasks)
        self.bloom = BloomIndexLayer(num_items, bloom_bits, bloom_hashes)
        self.ann = ANNLayer(num_clusters, d, num_active)
        self.fresh = ANNLayer(num_fresh_clusters, d, num_fresh)
        self.overarch = OverArchLayer(cfg)
        self.value_model = ValueModelLayer(self.num_tasks)
        # Model-level caches shared by main/fresh ANN and OverArch.
        self.register_buffer("codes", torch.zeros((num_items, d), dtype=torch.int8))
        self.register_buffer("code_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("item_cache", torch.zeros((num_items, d), dtype=torch.float32))

    def _score_topk(self, q: torch.Tensor, cand: torch.Tensor, topk: int):
        if cand.numel() == 0:
            return cand, cand.to(torch.float32)
        c8 = self.codes.index_select(0, cand).to(torch.float32)
        scores = c8.matmul(q) * self.code_scale
        k = topk if topk < cand.shape[0] else cand.shape[0]
        top = torch.topk(scores, k)
        return cand.index_select(0, top.indices), top.values

    def _filter_score(
        self, q: torch.Tensor, cand: torch.Tensor, groups: List[torch.Tensor], ann_topk: int
    ) -> torch.Tensor:
        if cand.numel() == 0:
            return cand
        if len(groups) > 0:
            cand = cand[self.bloom.match_groups(groups, cand)]
        if cand.numel() == 0:
            return cand
        ids, scores = self._score_topk(q, cand, ann_topk)
        return ids

    def forward(
        self,
        user_idx: int,
        groups: List[torch.Tensor],
        exclude_ids: torch.Tensor,
        n_probe: int,
        ann_topk: int,
        final_topk: int,
    ):
        device = self.codes.device
        uidx = torch.zeros(1, dtype=torch.int64, device=device)
        uidx[0] = user_idx
        u_all = self.user_tower.embed_all_tasks(uidx).squeeze(1)  # (T, D)

        cand_parts: List[torch.Tensor] = []
        for ti in range(u_all.shape[0]):
            q = u_all[ti]
            # main index (probe-then-filter co-design)
            cm = self.ann.gather(self.ann.probe(q, n_probe))
            cand_parts.append(self._filter_score(q, cm, groups, ann_topk))
            # fresh / streaming index
            cf = self.fresh.gather(self.fresh.probe(q, n_probe))
            cand_parts.append(self._filter_score(q, cf, groups, ann_topk))
        cand = torch.unique(torch.cat(cand_parts))

        if exclude_ids.numel() > 0:
            excl = torch.zeros(self.codes.shape[0], dtype=torch.bool, device=device)
            excl.index_fill_(0, exclude_ids, True)
            cand = cand[~excl.index_select(0, cand)]
        if cand.numel() == 0:
            return cand, cand.to(torch.float32)

        task_scores = self.overarch.score_all_tasks(u_all, self.item_cache, cand)  # (T, M)
        composite = self.value_model.aggregate(task_scores)  # (M,)
        k = final_topk if final_topk < cand.shape[0] else cand.shape[0]
        top = torch.topk(composite, k)
        return cand.index_select(0, top.indices), top.values


# --------------------------------------------------------------------------- #
# Wrapper with metadata + eager request facade
# --------------------------------------------------------------------------- #
class SilverTorchModel(nn.Module):
    def __init__(
        self,
        core: RetrievalCore,
        model_cfg: ModelConfig,
        index_cfg: IndexConfig,
        num_users: int,
        item_ids: list[str],
        item_titles: list[str],
        item_features: list[list[str]],
        feature_vocab: dict[str, list[str]],
        hist_nnz: int = 0,
    ):
        super().__init__()
        self.core = core
        self.model_cfg = model_cfg
        self.tasks = list(model_cfg.tasks)
        self.value_model_formula = model_cfg.value_model_formula
        self.num_users = num_users
        self.item_ids = item_ids
        self.item_titles = item_titles
        self.item_features = item_features
        self.feature_vocab = feature_vocab
        # serving defaults
        self.n_probe = index_cfg.n_probe
        self.ann_topk = index_cfg.ann_topk
        self.final_topk = index_cfg.final_topk
        # per-user history (CSR), for exclude-seen + UI. In state_dict; not used
        # by the scripted core. Sized for strict load_state_dict.
        self.register_buffer("hist_items", torch.zeros(hist_nnz, dtype=torch.int64))
        self.register_buffer("hist_offsets", torch.zeros(num_users + 1, dtype=torch.int64))

    @property
    def num_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_active(self) -> int:
        return int(self.core.ann.cluster_items.shape[0])

    @property
    def n_fresh(self) -> int:
        return int(self.core.fresh.cluster_items.shape[0])

    def user_history(self, user_idx: int) -> list[int]:
        s = int(self.hist_offsets[user_idx])
        e = int(self.hist_offsets[user_idx + 1])
        return self.hist_items[s:e].tolist()

    def _build_groups(self, filters: dict[str, list[str]] | None) -> list[torch.Tensor]:
        """filters {feature:[values]} -> AND-of-OR query-bit tensors."""
        if not filters:
            return []
        groups: list[torch.Tensor] = []
        for feature, values in filters.items():
            vals = [v for v in values if v]
            if not vals:
                continue
            term_bits = [self.core.bloom.token_bits(f"{feature}={v}") for v in vals]
            groups.append(torch.stack(term_bits, dim=0))  # (terms, W)
        return groups

    @torch.no_grad()
    def recommend(
        self,
        user_idx: int,
        filters: dict[str, list[str]] | None = None,
        exclude_item_idx: set[int] | None = None,
        topk: int | None = None,
    ) -> list[Recommendation]:
        device = self.core.codes.device
        groups = self._build_groups(filters)
        excl = torch.tensor(
            sorted(exclude_item_idx) if exclude_item_idx else [],
            dtype=torch.int64, device=device,
        )
        ids, scores = self.core(
            user_idx, groups, excl, self.n_probe, self.ann_topk, topk or self.final_topk
        )
        fresh_set = set(self.core.fresh.cluster_items.tolist())
        out: list[Recommendation] = []
        for iid, sc in zip(ids.tolist(), scores.tolist()):
            out.append(
                Recommendation(
                    item_id=self.item_ids[iid],
                    title=self.item_titles[iid],
                    score=float(sc),
                    features=self.item_features[iid],
                    source="fresh" if iid in fresh_set else "main",
                )
            )
        return out
