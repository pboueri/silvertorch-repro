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
| Two-tower model, multi-task | `model/two_tower.py` — shared user/item tables, **task-specific user dense layers**, shared item embeddings |
| Fused **Int8 IVF ANN** | `index/ivf.py` + `index/quantize.py` — KMeans++ clusters, probe top-n, global top-k; symmetric Int8 codes |
| **Bloom index** feature filtering | `index/bloom.py` — per-item M-bit signatures, `(VB & QB)==QB` match, AND/OR/NOT predicates |
| **Probe-then-Filter** co-design (Algorithm 1) | `index/codesign.py` — filter only items in probed clusters; equivalence to filter-then-probe is tested |
| **OverArch** learned-similarity re-ranker | `model/overarch.py` — MLP over `[u, v, u*v]`, one head per task, cached item embeddings |
| **Value Model** multi-task aggregation | `model/value_model.py` — composite score from a parsed formula AST |
| Publish flow + **model snapshot** | `indexer/publish.py`, `index/snapshot.py` — versioned, self-contained serving artifact |
| **Streaming fresh index** | `indexer/` — new items served via a fresh index with the same layout, merged at serve time |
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
* **Serving API** (`silvertorch serve`) — loads a snapshot and serves the unified
  forward pass (User Tower → co-designed ANN+Bloom → merge main/fresh → OverArch
  → Value Model). Renders a **server-side** UI and exposes a JSON API. Hot-reloads
  snapshots in place when the indexer pings `/admin/reload`.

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
Int8 quantization fidelity, IVF recall vs brute force, Probe-then-Filter
equivalence (Algorithm 1), the streaming fresh index, fresh→main absorption, and
API hot-reload in place.

## Caveats vs. the paper

This is an educational reproduction. It implements the **algorithms** in plain
PyTorch, not the paper's fused CUDA kernels (`and.b64`, warp-tiled index-matmul),
multi-GPU sharding, or production throughput engineering. Item embeddings here
come from a learned id table, so "fresh" items are modeled as known-but-held-out
items arriving via the stream (a feature-based item tower would let genuinely new
items be embedded on the fly).
