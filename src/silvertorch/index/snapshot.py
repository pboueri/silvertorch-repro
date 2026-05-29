"""Snapshot: the published, self-contained serving artifact.

Because every index now lives inside ``SilverTorchModel`` as registered buffers,
the snapshot is simply the model's ``state_dict`` plus enough metadata to
reconstruct its shapes — exactly the paper's "model snapshot containing all
weight tensors and index tensors". Snapshots are versioned so the serving API
can atomically hot-swap to a new one (model update in place) and the streaming
indexer can publish fresh-index updates independently.

Layout::

    artifacts/
      CURRENT                 # text file naming the live version dir
      snapshots/<version>/
        meta.json             # config + shapes + vocab
        items.json            # ids, titles, feature tokens
        model.pt              # SilverTorchModel.state_dict()
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import torch

from ..config import IndexConfig, ModelConfig
from ..model import RetrievalCore, SilverTorchModel


# ----------------------------------------------------------------- versioning
def current_version(artifacts_dir: Path) -> str | None:
    p = artifacts_dir / "CURRENT"
    return p.read_text().strip() if p.exists() else None


def set_current_version(artifacts_dir: Path, version: str) -> None:
    (artifacts_dir / "CURRENT").write_text(version)


def snapshot_dir(artifacts_dir: Path, version: str) -> Path:
    return artifacts_dir / "snapshots" / version


_version_counter = itertools.count()


def new_version() -> str:
    return f"v{time.time_ns()}_{next(_version_counter)}"


# ----------------------------------------------------------------- persistence
def save_snapshot(model: SilverTorchModel, artifacts_dir: Path, version: str) -> Path:
    d = snapshot_dir(artifacts_dir, version)
    d.mkdir(parents=True, exist_ok=True)
    core = model.core
    meta = {
        "version": version,
        "created_at": time.time(),
        "num_users": model.num_users,
        "num_items": model.num_items,
        "emb_dim": model.model_cfg.emb_dim,
        "model_cfg": model.model_cfg.model_dump(),
        "index_cfg": {
            "n_probe": model.n_probe,
            "ann_topk": model.ann_topk,
            "final_topk": model.final_topk,
        },
        "feature_vocab": model.feature_vocab,
        "shapes": {
            "num_clusters": int(core.ann.centroids.shape[0]),
            "num_active": int(core.ann.cluster_items.shape[0]),
            "num_fresh_clusters": int(core.fresh.centroids.shape[0]),
            "num_fresh": int(core.fresh.cluster_items.shape[0]),
            "bloom_bits": core.bloom.bits,
            "bloom_hashes": core.bloom.hashes,
            "hist_nnz": int(model.hist_items.shape[0]),
        },
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    (d / "items.json").write_text(
        json.dumps(
            {
                "item_ids": model.item_ids,
                "item_titles": model.item_titles,
                "item_features": model.item_features,
            }
        )
    )
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, d / "model.pt")
    return d


def build_model_from_meta(meta: dict, items: dict, index_cfg: IndexConfig | None = None) -> SilverTorchModel:
    """Construct an (unpopulated) SilverTorchModel with shapes from ``meta``."""
    model_cfg = ModelConfig(**meta["model_cfg"])
    s = meta["shapes"]
    core = RetrievalCore(
        num_users=meta["num_users"],
        num_items=meta["num_items"],
        cfg=model_cfg,
        num_clusters=s["num_clusters"],
        num_active=s["num_active"],
        num_fresh_clusters=s["num_fresh_clusters"],
        num_fresh=s["num_fresh"],
        bloom_bits=s["bloom_bits"],
        bloom_hashes=s["bloom_hashes"],
    )
    icfg = index_cfg or IndexConfig(**meta["index_cfg"])
    model = SilverTorchModel(
        core=core,
        model_cfg=model_cfg,
        index_cfg=icfg,
        num_users=meta["num_users"],
        item_ids=items["item_ids"],
        item_titles=items["item_titles"],
        item_features=items["item_features"],
        feature_vocab=meta["feature_vocab"],
        hist_nnz=s["hist_nnz"],
    )
    return model


def load_snapshot(artifacts_dir: Path, version: str, device: str = "cpu") -> SilverTorchModel:
    d = snapshot_dir(artifacts_dir, version)
    meta = json.loads((d / "meta.json").read_text())
    items = json.loads((d / "items.json").read_text())
    model = build_model_from_meta(meta, items)
    state = torch.load(d / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
