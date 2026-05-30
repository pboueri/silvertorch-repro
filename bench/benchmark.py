"""Retrieval benchmark for the SilverTorch reproduction.

Builds a randomly-initialized index at a configurable scale (no training) and
times the in-model retrieval forward, broken down by stage. Use it to measure
optimizations (e.g. the vectorized gather, or a fused CUDA kernel).

    uv run python bench/benchmark.py --items 500000 --clusters 1024 --probe 32

Reports per-query latency (p50/p90) and QPS on the active device (MPS/CUDA/CPU).
"""

from __future__ import annotations

import argparse
import time

import torch

from silvertorch.config import ModelConfig
from silvertorch.index.ivf import build_ivf_routing
from silvertorch.index.quantize import QuantizedEmbeddings
from silvertorch.model.silvertorch_model import RetrievalCore


def build_random_core(
    n_items: int, dim: int, n_clusters: int, bloom_bits: int, bloom_hashes: int,
    n_tasks: int, device: str, seed: int = 0,
) -> RetrievalCore:
    torch.manual_seed(seed)
    tasks = [f"t{i}" for i in range(n_tasks)]
    cfg = ModelConfig(
        emb_dim=dim,
        tasks=tasks,
        task_thresholds={t: 0.0 for t in tasks},
        overarch_hidden=[128],
        value_model_formula=" + ".join(tasks),
    )
    item_emb = torch.randn(n_items, dim)
    active = torch.arange(n_items)
    centroids, items, offs = build_ivf_routing(item_emb, active, n_clusters, 8, seed)
    quant = QuantizedEmbeddings.quantize(item_emb)

    core = RetrievalCore(
        num_users=1000, num_items=n_items, cfg=cfg,
        num_clusters=int(centroids.shape[0]), num_active=n_items,
        num_fresh_clusters=0, num_fresh=0,
        bloom_bits=bloom_bits, bloom_hashes=bloom_hashes,
    )
    core.ann.centroids.copy_(centroids)
    core.ann.cluster_items.copy_(items)
    core.ann.cluster_offsets.copy_(offs)
    core.codes.copy_(quant.codes)
    core.code_scale.fill_(quant.scale)
    core.item_cache.copy_(item_emb)
    core.value_model.weights.fill_(1.0)
    # Random categorical features for the bloom index.
    feats = [[f"genre=g{i % 20}", f"decade=d{i % 12}"] for i in range(n_items)]
    core.bloom.fill_from_features(feats)
    return core.to(device).eval()


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, iters: int, device: str, warmup: int = 10) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        lat.append((time.perf_counter() - t0) * 1e3)  # ms
    return sorted(lat)


def pct(sorted_lat: list[float], p: float) -> float:
    return sorted_lat[min(len(sorted_lat) - 1, int(p * len(sorted_lat)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=200_000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--clusters", type=int, default=1024)
    ap.add_argument("--probe", type=int, default=32)
    ap.add_argument("--ann-topk", type=int, default=2000)
    ap.add_argument("--final-topk", type=int, default=50)
    ap.add_argument("--bloom-bits", type=int, default=1024)
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"device={device}  items={args.items:,}  dim={args.dim}  clusters={args.clusters}  "
          f"probe={args.probe}  tasks={args.tasks}")
    core = build_random_core(
        args.items, args.dim, args.clusters, args.bloom_bits, 5, args.tasks, device
    )

    excl = torch.zeros(0, dtype=torch.int64, device=device)
    groups: list[torch.Tensor] = []
    # one OR-group filter (genre=g3) to exercise the bloom path
    g3 = core.bloom.token_bits("genre=g3").unsqueeze(0)

    def run_no_filter():
        core(0, groups, excl, args.probe, args.ann_topk, args.final_topk)

    def run_with_filter():
        core(0, [g3], excl, args.probe, args.ann_topk, args.final_topk)

    for name, fn in [("retrieve (no filter)", run_no_filter), ("retrieve (1 filter)", run_with_filter)]:
        lat = time_fn(fn, args.iters, device)
        print(f"  {name:24s}  p50={pct(lat,.5):7.3f}ms  p90={pct(lat,.9):7.3f}ms  "
              f"QPS={1000/pct(lat,.5):8.1f}")

    # Stage microbench: gather (the historically host-synchronizing step).
    q = core.user_tower.embed_all_tasks(torch.zeros(1, dtype=torch.long, device=device)).squeeze(1)[0]
    probe_ids = core.ann.probe(q, args.probe)

    def run_gather():
        core.ann.gather(probe_ids)

    lat = time_fn(run_gather, args.iters * 2, device)
    cand = core.ann.gather(probe_ids)
    print(f"  gather                    p50={pct(lat,.5):7.3f}ms  (candidates={cand.numel():,})")

    # Fused native score kernel vs PyTorch gather+matmul (CPU/CUDA; MPS→pytorch).
    from silvertorch import kernels

    codes, scale = core.codes, float(core.code_scale)
    print(f"  fused-score backend: {kernels.backend()}")
    if device != "mps":
        lp = time_fn(lambda: (codes.index_select(0, cand).float() @ q.float()) * scale,
                     args.iters, device)
        lf = time_fn(lambda: kernels.fused_score(codes, cand, q, scale), args.iters, device)
        print(f"  score pytorch p50={pct(lp,.5):.3f}ms | fused p50={pct(lf,.5):.3f}ms "
              f"({pct(lp,.5)/pct(lf,.5):.2f}x)")


if __name__ == "__main__":
    main()
