"""Central configuration for the SilverTorch reproduction.

Every component (training, indexing, serving, frontend) reads from a single
`Config` object so the system is easy to specialize for a new user/item domain:
point it at a different dataset loader and tweak the dims/filters here.

Values can be overridden with environment variables prefixed ``ST_`` (nested
fields use ``__``), e.g. ``ST_MODEL__EMB_DIM=128`` or ``ST_DEVICE=cpu``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_device() -> str:
    """Prefer Apple-Silicon MPS, fall back to CUDA, else CPU.

    The paper targets GPUs; on a MacBook Air we transparently use MPS when it is
    available, which gives a meaningful speedup over CPU for the matmuls.
    """
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class DataConfig(BaseModel):
    """Dataset selection. Defaults to MovieLens 25M (auto-downloaded)."""

    name: str = "ml-25m"
    root: Path = Path("data")
    # MovieLens download URL template (overridable for ml-100k / ml-1m).
    url: str = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
    # Subsample interactions for a laptop-friendly run. None = use everything.
    # 25M ratings train slowly on CPU; ~2M keeps a full publish under a few minutes.
    max_interactions: int | None = 2_000_000
    # A rating >= this counts as a positive interaction (implicit feedback).
    positive_threshold: float = 3.5
    seed: int = 13


class ModelConfig(BaseModel):
    emb_dim: int = 64  # paper uses 128; 64 is plenty for a laptop demo
    # Multi-task heads. Each task defines a positive label rule over the rating.
    # The user tower shares its embedding table but applies a task-specific dense
    # layer per task; item embeddings are shared across tasks (as in the paper).
    tasks: list[str] = ["engage", "love"]
    task_thresholds: dict[str, float] = {"engage": 3.5, "love": 4.5}
    # OverArch re-ranker MLP hidden sizes.
    overarch_hidden: list[int] = [128, 64]
    # Value Model: composite score = weighted blend of per-task OverArch scores.
    # Expressed as a formula over task names (parsed into an AST at serve time).
    value_model_formula: str = "0.6 * love + 0.4 * engage"


class TrainConfig(BaseModel):
    epochs: int = 3
    batch_size: int = 4096
    lr: float = 5e-3
    weight_decay: float = 1e-6
    num_negatives: int = 4  # in-batch sampled negatives per positive


class IndexConfig(BaseModel):
    # ---- IVF ANN ----
    n_clusters: int = 256          # KMeans++ centroids (IVF lists)
    n_probe: int = 16              # clusters probed per query
    ann_topk: int = 2000           # pre-filter candidates fed to OverArch (O(10k) in paper)
    kmeans_iters: int = 15
    int8: bool = True              # Int8-quantize item embeddings for ANN
    # ---- Bloom index (feature filtering) ----
    bloom_bits: int = 1024         # M bits per item signature (paper default 1024)
    bloom_hashes: int = 5          # K hash functions (paper uses 5)
    # ---- Co-design ----
    probe_then_filter: bool = True  # Algorithm 1; False = filter-then-probe
    # Final number of recommendations returned after OverArch + Value Model.
    final_topk: int = 50


class ServeConfig(BaseModel):
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # The indexer notifies this URL after publishing a new snapshot.
    api_base_url: str = "http://127.0.0.1:8000"


class IndexerConfig(BaseModel):
    # Seconds between scheduled publish/streaming passes.
    full_publish_interval_s: int = 600   # full rebuild every 10 min
    stream_interval_s: int = 20          # apply fresh-index updates every 20s
    # Items withheld from the first main index, available to "arrive" via the
    # streaming demo (so the fresh index has something to add).
    initial_holdout: int = 300


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ST_", env_nested_delimiter="__", extra="ignore"
    )

    device: str = Field(default_factory=default_device)
    artifacts_dir: Path = Path("artifacts")  # where snapshots are published
    events_path: Path = Path("artifacts/stream_events.jsonl")  # streaming source

    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    index: IndexConfig = IndexConfig()
    serve: ServeConfig = ServeConfig()
    indexer: IndexerConfig = IndexerConfig()

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.data.root.mkdir(parents=True, exist_ok=True)


def load_config() -> Config:
    cfg = Config()
    cfg.ensure_dirs()
    return cfg


# Convenience for scripts that just want the singleton.
CONFIG = load_config() if os.environ.get("ST_EAGER_CONFIG") else None
