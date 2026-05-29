"""IVF index *builders* (KMeans++ clustering).

The runtime ANN search now lives in ``model.layers.ANNLayer`` (Index as Model).
This module only builds the routing tensors at publish time: centroids and the
per-cluster item lists (the paper's offsets ``O`` and lengths ``L``), with
``cluster_items`` holding **global** item ids so the main and fresh indexes can
share one quantized embedding table.
"""

from __future__ import annotations

import torch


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


def kmeans(x: torch.Tensor, k: int, iters: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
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


def build_ivf_routing(
    item_emb_full: torch.Tensor,
    active_ids: torch.Tensor,
    n_clusters: int,
    iters: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cluster the ``active_ids`` subset; return (centroids, cluster_items, offsets).

    ``cluster_items`` stores global ids grouped by cluster; ``offsets`` are the
    boundaries into it.
    """
    item_emb_full = item_emb_full.detach().to(torch.float32)
    active_ids = active_ids.to(torch.long)
    x = item_emb_full[active_ids]
    centroids, assign = kmeans(x, n_clusters, iters, seed)
    order = torch.argsort(assign)
    sorted_assign = assign[order]
    counts = torch.bincount(sorted_assign, minlength=centroids.shape[0])
    offsets = torch.zeros(centroids.shape[0] + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(counts, dim=0)
    cluster_items = active_ids[order].to(torch.long)  # global ids
    return centroids, cluster_items, offsets
