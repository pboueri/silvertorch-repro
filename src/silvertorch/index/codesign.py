"""Co-designed ANN search + Bloom filtering (the paper's Algorithm 1).

Key insight: ANN only scores items inside the probed clusters, so filtering the
*entire* pool wastes work. **Probe-then-Filter** first selects clusters, then
runs the Bloom filter only on those candidates. Because ANN probing and Bloom
filtering are independent conjunctive predicates, Probe-then-Filter and
Filter-then-Probe return identical results — verified in the tests.
"""

from __future__ import annotations

import torch

from .bloom import BloomIndex, Predicate
from .ivf import IVFIndex


def probe_then_filter(
    ivf: IVFIndex,
    bloom: BloomIndex | None,
    query: torch.Tensor,
    predicate: Predicate | None,
    n_probe: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Phase 1: ANN probing.
    clusters = ivf.probe(query, n_probe)
    cand = ivf.gather(clusters)
    if cand.numel() == 0:
        return cand, cand.to(torch.float32)
    # Phase 2: partial filtering — bloom only on items in probed clusters.
    if bloom is not None and predicate is not None:
        keep = bloom.match(predicate, cand)
        cand = cand[keep]
        if cand.numel() == 0:
            return cand, cand.to(torch.float32)
    # Phase 3: fused scoring on survivors.
    scores = ivf.score(query, cand)
    # Phase 4: global top-k.
    k = min(topk, cand.numel())
    top = torch.topk(scores, k)
    return cand[top.indices], top.values


def filter_then_probe(
    ivf: IVFIndex,
    bloom: BloomIndex | None,
    query: torch.Tensor,
    predicate: Predicate | None,
    n_probe: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline ordering (no co-design). Should match probe_then_filter exactly."""
    all_ids = torch.arange(ivf.num_items, device=query.device)
    allowed = (
        bloom.match(predicate, all_ids)
        if (bloom is not None and predicate is not None)
        else torch.ones(ivf.num_items, dtype=torch.bool, device=query.device)
    )
    cand = ivf.gather(ivf.probe(query, n_probe))
    if cand.numel() == 0:
        return cand, cand.to(torch.float32)
    cand = cand[allowed[cand]]
    if cand.numel() == 0:
        return cand, cand.to(torch.float32)
    scores = ivf.score(query, cand)
    k = min(topk, cand.numel())
    top = torch.topk(scores, k)
    return cand[top.indices], top.values
