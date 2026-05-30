# SilverTorch — local reproduction

A small, runnable reproduction of **SilverTorch: A Unified Model-based System to
Democratize Large-Scale Recommendation on GPUs** (Xue et al., Meta, SIGIR '26,
[arXiv:2511.14881](https://arxiv.org/abs/2511.14881)).

The paper's thesis is that retrieval for large recommenders shouldn't be a pile
of separate services (ANN index service + feature-filtering service + ranker).
Instead, fold **every** serving component into one PyTorch model as tensor ops.
This repo reimplements those components faithfully **but at laptop scale** — they
run on CPU or Apple-Silicon **MPS**, no CUDA required. (The paper explicitly
notes a CPU PyTorch runtime is a supported config for small scale.)

## What's reproduced

| Paper component | Here |
| --- | --- |
| **Index as Model** | `model/silvertorch_model.py` — one `nn.Module` (`RetrievalCore`) whose `forward` *is* the retrieval pipeline; every index is a **registered buffer**, so the snapshot is just the model's `state_dict` and `.to(device)` moves the whole index |
| Compile to graph | the `RetrievalCore` forward is **`torch.jit.script`-able** (tested), mirroring the paper's "compile … and scripting" |
| Two-tower model, multi-task | `model/two_tower.py` — shared user table + **per-task user dense layers** (`ModuleList`, integer task ids), shared item embeddings |
| Fused **Int8 IVF ANN** layer | `model/layers.py::ANNLayer` (+ `index/ivf.py` builder, `index/quantize.py`) — KMeans++ clusters, probe top-n, global top-k; symmetric Int8 codes |
| **Bloom index** layer | `model/layers.py::BloomIndexLayer` — per-item M-bit signatures, `(VB & QB)==QB` match, AND-of-OR query groups |
| **Probe-then-Filter** co-design (Algorithm 1) | inside `RetrievalCore.forward` — filter only items in probed clusters |
| **OverArch** learned-similarity layer | `model/layers.py::OverArchLayer` — per-task MLP over `[u, v, u*v]`, cached item embeddings |
| **Value Model** layer | `model/layers.py::ValueModelLayer` — linear multi-task aggregation (formula parsed to buffer weights) |
| Publish flow ("model composer") + **snapshot** | `indexer/publish.py`, `index/snapshot.py` — assembles the `SilverTorchModel`; snapshot = `state_dict` + meta |
| **Streaming fresh index** | a second `ANNLayer` submodule, rebuilt per stream pass and merged at serve time |
| **In-place model updates** | `api/app.py` — atomic hot-swap on `/admin/reload` |

## Architecture — two services + a UI

```
                 publishes versioned snapshots to ./artifacts
  ┌────────────────────────┐                         ┌──────────────────────────┐
  │  Indexer  (process #1)  │ ── POST /admin/reload ─▶ │  Serving API (process #2) │
  │  APScheduler:           │                         │  FastAPI + Jinja2 SSR UI  │
  │   • full publish (10m)  │                         │   • loads CURRENT snapshot│
  │   • stream pass (20s)   │ ◀── reads ./artifacts ── │   • hot-swaps in place    │
  └────────────────────────┘                         └──────────────────────────┘
```

* **Indexer** (`silvertorch index`) — the offline/streaming process. Trains once
  (weights cached), builds the Int8 IVF + Bloom indexes, writes a versioned
  snapshot, and notifies the API. On a schedule it does full rebuilds and applies
  streaming arrivals into the fresh index.
* **Serving API** (`silvertorch serve`) — loads a snapshot (`SilverTorchModel`)
  and serves the unified forward pass — `RetrievalCore.forward`: User Tower →
  co-designed ANN+Bloom → merge main/fresh → OverArch → Value Model. The request
  facade (`SilverTorchModel.recommend`) only does the Python bits a graph can't
  hold (hashing a filter dict to Bloom query-bits, mapping ids→titles). Renders a
  **server-side** UI and exposes a JSON API. Hot-reloads snapshots in place when
  the indexer pings `/admin/reload`.

`httpx` is used for the indexer→API notification, the dataset download, and the
JSON client; the UI is rendered server-side by the API.

## Quickstart (MacBook Air friendly)

```bash
uv sync                      # installs torch (CPU/MPS), fastapi, etc. on Python 3.12

# Terminal 1 — train + build the first index, then keep indexing on a schedule.
uv run silvertorch index     # first run downloads MovieLens 25M & trains (minutes)

# Terminal 2 — serve the model + UI.
uv run silvertorch serve     # open http://127.0.0.1:8000

# Terminal 3 — simulate streaming arrivals; watch the "fresh" count rise in the UI.
uv run silvertorch stream-emit --n 100
```

> **First run note:** MovieLens 25M is ~250 MB and full training on CPU is slow,
> so the loader subsamples to 2M interactions by default
> (`ST_DATA__MAX_INTERACTIONS`). Set it to a smaller number for a faster demo, or
> `0`/unset with a config edit to use everything. To skip the big download
> entirely, point at MovieLens 100K:
>
> ```bash
> ST_DATA__NAME=ml-100k \
> ST_DATA__URL=https://files.grouplens.org/datasets/movielens/ml-100k.zip \
> uv run silvertorch publish
> ```

### Run one publish without the scheduler

```bash
uv run silvertorch publish   # single full publish; sets ./artifacts/CURRENT
```

## Configuration

Everything is in `src/silvertorch/config.py` and overridable via `ST_`-prefixed
env vars (nested with `__`). Examples:

```bash
ST_DEVICE=cpu                       # force CPU instead of MPS
ST_MODEL__EMB_DIM=128               # paper uses 128
ST_INDEX__N_PROBE=32                # IVF probes
ST_INDEX__BLOOM_BITS=1024           # bloom signature size
ST_MODEL__VALUE_MODEL_FORMULA="0.7*love + 0.3*engage"
```

## Specializing to a new user/item domain

The whole system consumes a generic `Dataset` (`data/base.py`): contiguous
user/item ids, implicit-feedback interactions, per-item categorical feature
tokens (for Bloom filtering), and titles. To add a domain:

1. Write a `DatasetLoader` returning a `Dataset` (see `data/movielens.py`).
2. Register it in `data/movielens.py::get_loader` (or import your own).
3. Set feature tokens (`"genre=Comedy"`, `"lang=en"`, …) — these become the
   filterable Bloom attributes and UI controls automatically.

Nothing in training, indexing, or serving is MovieLens-specific.

## Tests

```bash
uv run pytest -q
```

End-to-end tests use a synthetic clustered dataset (no download) and cover:
train → publish → serve → recommend, recommendation relevance, Bloom filtering,
Int8 quantization fidelity, IVF recall vs brute force, the streaming fresh index,
fresh→main absorption, and API hot-reload in place. Plus **Index-as-Model
fidelity checks**: every index tensor appears in `state_dict`, `.to(device)`
moves all index buffers, and `torch.jit.script(model.core)` compiles and matches
eager output.

## Performance

See [`bench/`](bench/) for a benchmark harness and a writeup. Highlights:

- **Vectorized `gather`** (shipped): the original Python loop did `int(tensor)`
  per probed cluster, forcing device→host syncs that were *half* the MPS latency.
  The device-resident rewrite gives **12–23× lower latency on MPS** (25 → 440
  QPS) — still scriptable, equivalence-tested.
- **Fused Int8 score kernel** (`csrc/`, opt-in): a C++ kernel that streams Int8
  rows without the `(M, D)` float gather temporary — **~1.6–2.8× over PyTorch**
  once auto-vectorized and the temp is large enough (at tiny scale, BLAS wins).
- **CUDA kernels** (`csrc/fused_score_cuda.cu`): warp-per-candidate fused scoring
  + `and.b64` bloom, faithful to the paper — builds under `nvcc` but **untested
  here** (no CUDA on a MacBook Air).

## Caveats vs. the paper

This is an educational reproduction. It implements the **algorithms** in plain
PyTorch; the paper's headline throughput lives in fused CUDA kernels (`and.b64`,
warp-tiled index-matmul), multi-GPU sharding, and production engineering. The
`csrc/` kernels reproduce the *shape* of that work (and a measurable CPU win),
but the warp-level GPU version is provided as source only — uncompiled on this
hardware.

* **Index as Model is faithful**: ANN + Bloom + OverArch + Value Model are
  `nn.Module` layers, indexes are registered buffers, serving is one `forward`,
  and the core compiles via `torch.jit.script`. The *general* path (string→bits
  hashing, id→title mapping, non-linear Value Model conditions) stays in an eager
  facade outside the scripted boundary — the in-model Value Model is a linear
  blend, so non-linear business formulas fall back to eager. (`torch.jit.script`
  is deprecated upstream in favor of `torch.export`/`torch.compile`; it's used
  here to mirror the paper's "scripting".)
* Item embeddings come from a learned id table, so "fresh" items are modeled as
  known-but-held-out items arriving via the stream (a feature-based item tower
  would let genuinely new items be embedded on the fly).
