"""Int8 IVF (inverted-file) ANN index.

Mirrors the paper's clustering-based ANN:

1. KMeans++ over item embeddings produces ``n_clusters`` centroids (the IVF
   lists), stored as flat ``cluster_items`` + ``cluster_offsets`` tensors (the
   paper's offsets ``O`` and lengths ``L``).
2. At query time we probe the ``n_probe`` clusters whose centroid has the
   largest dot product with the query, gather their items, and score them.

Item embeddings are Int8-quantized. The co-design (probe-then-filter) lives in
``codesign.py`` and reuses :meth:`probe` / :meth:`gather` / :meth:`score`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .quantize import QuantizedEmbeddings


def _kmeans_pp_init(x: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    centers = torch.empty((k, x.shape[1]), dtype=x.dtype, device=x.device)
    first = int(torch.randint(0, n, (1,), generator=generator, device=x.device))
    centers[0] = x[first]
    closest = torch.cdist(x, centers[:1]).squeeze(1) ** 2
    for i in range(1, k):
        probs = closest / closest.sum().clamp_min(1e-12)
        nxt = int(torch.multinomial(probs, 1, generator=generator))
        centers[i] = x[nxt]
        d = torch.cdist(x, centers[i : i + 1]).squeeze(1) ** 2
        closest = torch.minimum(closest, d)
    return centers


def _kmeans(x: torch.Tensor, k: int, iters: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    k = min(k, x.shape[0])
    centers = _kmeans_pp_init(x, k, g)
    assign = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    for _ in range(iters):
        assign = torch.cdist(x, centers).argmin(dim=1)
        for c in range(k):
            members = x[assign == c]
            if members.shape[0] > 0:
                centers[c] = members.mean(dim=0)
    assign = torch.cdist(x, centers).argmin(dim=1)
    return centers, assign


@dataclass
class IVFIndex:
    centroids: torch.Tensor       # (C, D) float32
    cluster_items: torch.Tensor   # (N,) long — item ids grouped by cluster
    cluster_offsets: torch.Tensor # (C+1,) long — boundaries into cluster_items
    quant: QuantizedEmbeddings    # int8 item embeddings, indexed by item id
    dim: int

    @property
    def num_items(self) -> int:
        return self.quant.num_items

    @property
    def num_clusters(self) -> int:
        return self.centroids.shape[0]

    # -------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        item_emb_full: torch.Tensor,
        active_ids: torch.Tensor,
        n_clusters: int,
        kmeans_iters: int,
        int8: bool,
        seed: int,
        quant: QuantizedEmbeddings | None = None,
    ) -> "IVFIndex":
        """Cluster the ``active_ids`` subset; Int8 codes cover the *full* corpus.

        ``cluster_items`` therefore stores **global** item ids, and a ``quant``
        table can be shared between the main index and a fresh/streaming index.
        """
        item_emb_full = item_emb_full.detach().to(torch.float32)
        if quant is None:
            quant = QuantizedEmbeddings.quantize(item_emb_full)
        active_ids = active_ids.to(torch.long)
        x = item_emb_full[active_ids]
        centroids, assign = _kmeans(x, n_clusters, kmeans_iters, seed)
        order = torch.argsort(assign)
        sorted_assign = assign[order]
        counts = torch.bincount(sorted_assign, minlength=centroids.shape[0])
        offsets = torch.zeros(centroids.shape[0] + 1, dtype=torch.long)
        offsets[1:] = torch.cumsum(counts, dim=0)
        return cls(
            centroids=centroids,
            cluster_items=active_ids[order].to(torch.long),  # global ids
            cluster_offsets=offsets,
            quant=quant,
            dim=item_emb_full.shape[1],
        )

    # -------------------------------------------------------------- query
    def probe(self, query: torch.Tensor, n_probe: int) -> torch.Tensor:
        """Return the ids of the ``n_probe`` closest clusters (by dot product)."""
        sims = self.centroids @ query
        n_probe = min(n_probe, self.num_clusters)
        return torch.topk(sims, n_probe).indices

    def gather(self, clusters: torch.Tensor) -> torch.Tensor:
        """Concatenate the item ids belonging to the given clusters."""
        parts = [
            self.cluster_items[self.cluster_offsets[c] : self.cluster_offsets[c + 1]]
            for c in clusters.tolist()
        ]
        if not parts:
            return torch.empty(0, dtype=torch.long, device=self.cluster_items.device)
        return torch.cat(parts)

    def score(self, query: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        return self.quant.scores(query, item_ids)

    def search(
        self, query: torch.Tensor, n_probe: int, topk: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plain IVF search (no filtering). Returns (item_ids, scores)."""
        cand = self.gather(self.probe(query, n_probe))
        if cand.numel() == 0:
            return cand, cand.to(torch.float32)
        scores = self.score(query, cand)
        k = min(topk, cand.numel())
        top = torch.topk(scores, k)
        return cand[top.indices], top.values
