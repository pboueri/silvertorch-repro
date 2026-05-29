"""Snapshot: the published, self-contained serving artifact.

A snapshot bundles *everything the predictor needs* — model + OverArch weights,
the cached item embeddings, the Int8 IVF index, the Bloom index, an optional
fresh/streaming index, and item metadata — exactly the paper's "model snapshot
containing all weight tensors and index tensors". Snapshots are versioned on
disk so the serving API can atomically hot-swap to a new one (model update in
place) and the streaming indexer can update the fresh index independently.

Layout::

    artifacts/
      CURRENT                 # text file naming the live version dir
      snapshots/<version>/
        meta.json             # config, vocab, counts
        items.json            # ids, titles, feature tokens
        tensors.pt            # all weights + index tensors
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import ModelConfig
from ..model import OverArch, TwoTowerModel
from .bloom import BloomIndex
from .ivf import IVFIndex
from .quantize import QuantizedEmbeddings


@dataclass
class Snapshot:
    version: str
    model_cfg: ModelConfig
    num_users: int

    item_ids: list[str]
    item_titles: list[str]
    item_features: list[list[str]]
    feature_vocab: dict[str, list[str]]

    model: TwoTowerModel
    overarch: OverArch
    item_cache: torch.Tensor          # (N, D) float item embeddings for OverArch

    ivf: IVFIndex                      # main index (active items)
    bloom: BloomIndex                  # full-corpus feature signatures
    active_ids: torch.Tensor           # global ids routed by the main index
    # Compact per-user positive history (CSR), for excluding seen items + UI.
    hist_items: torch.Tensor           # (nnz,) long
    hist_offsets: torch.Tensor         # (num_users+1,) long
    fresh: IVFIndex | None = None      # streaming additions (shares quant + bloom)
    fresh_ids: torch.Tensor | None = None

    @property
    def num_items(self) -> int:
        return len(self.item_ids)

    def user_history(self, user_idx: int) -> list[int]:
        s = int(self.hist_offsets[user_idx])
        e = int(self.hist_offsets[user_idx + 1])
        return self.hist_items[s:e].tolist()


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
    # Nanosecond clock + a process-local counter so rapid successive publishes
    # (e.g. a full publish followed immediately by a stream pass) never collide.
    return f"v{time.time_ns()}_{next(_version_counter)}"


# ----------------------------------------------------------------- persistence
def save_snapshot(snap: Snapshot, artifacts_dir: Path) -> Path:
    d = snapshot_dir(artifacts_dir, snap.version)
    d.mkdir(parents=True, exist_ok=True)

    meta = {
        "version": snap.version,
        "created_at": time.time(),
        "num_users": snap.num_users,
        "num_items": snap.num_items,
        "feature_vocab": snap.feature_vocab,
        "model_cfg": snap.model_cfg.model_dump(),
        "n_active": int(snap.active_ids.numel()),
        "n_fresh": int(snap.fresh_ids.numel()) if snap.fresh_ids is not None else 0,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    (d / "items.json").write_text(
        json.dumps(
            {
                "item_ids": snap.item_ids,
                "item_titles": snap.item_titles,
                "item_features": snap.item_features,
            }
        )
    )

    tensors = {
        "model_state": snap.model.state_dict(),
        "overarch_state": snap.overarch.state_dict(),
        "item_cache": snap.item_cache.cpu(),
        "quant_codes": snap.ivf.quant.codes.cpu(),
        "quant_scale": snap.ivf.quant.scale,
        "main_centroids": snap.ivf.centroids.cpu(),
        "main_cluster_items": snap.ivf.cluster_items.cpu(),
        "main_offsets": snap.ivf.cluster_offsets.cpu(),
        "bloom_signatures": snap.bloom.signatures.cpu(),
        "bloom_bits": snap.bloom.bits,
        "bloom_hashes": snap.bloom.hashes,
        "active_ids": snap.active_ids.cpu(),
        "hist_items": snap.hist_items.cpu(),
        "hist_offsets": snap.hist_offsets.cpu(),
    }
    if snap.fresh is not None and snap.fresh_ids is not None:
        tensors.update(
            {
                "fresh_centroids": snap.fresh.centroids.cpu(),
                "fresh_cluster_items": snap.fresh.cluster_items.cpu(),
                "fresh_offsets": snap.fresh.cluster_offsets.cpu(),
                "fresh_ids": snap.fresh_ids.cpu(),
            }
        )
    torch.save(tensors, d / "tensors.pt")
    return d


def load_snapshot(artifacts_dir: Path, version: str, device: str = "cpu") -> Snapshot:
    d = snapshot_dir(artifacts_dir, version)
    meta = json.loads((d / "meta.json").read_text())
    items = json.loads((d / "items.json").read_text())
    t = torch.load(d / "tensors.pt", map_location=device, weights_only=False)

    model_cfg = ModelConfig(**meta["model_cfg"])
    dev = torch.device(device)

    model = TwoTowerModel(meta["num_users"], meta["num_items"], model_cfg).to(dev)
    model.load_state_dict(t["model_state"])
    model.eval()
    overarch = OverArch(model_cfg).to(dev)
    overarch.load_state_dict(t["overarch_state"])
    overarch.eval()

    quant = QuantizedEmbeddings(codes=t["quant_codes"].to(dev), scale=t["quant_scale"])
    ivf = IVFIndex(
        centroids=t["main_centroids"].to(dev),
        cluster_items=t["main_cluster_items"].to(dev),
        cluster_offsets=t["main_offsets"].to(dev),
        quant=quant,
        dim=model_cfg.emb_dim,
    )
    bloom = BloomIndex(
        signatures=t["bloom_signatures"].to(dev),
        bits=int(t["bloom_bits"]),
        hashes=int(t["bloom_hashes"]),
    )
    fresh = None
    fresh_ids = None
    if "fresh_centroids" in t:
        fresh = IVFIndex(
            centroids=t["fresh_centroids"].to(dev),
            cluster_items=t["fresh_cluster_items"].to(dev),
            cluster_offsets=t["fresh_offsets"].to(dev),
            quant=quant,  # shared
            dim=model_cfg.emb_dim,
        )
        fresh_ids = t["fresh_ids"].to(dev)

    return Snapshot(
        version=meta["version"],
        model_cfg=model_cfg,
        num_users=meta["num_users"],
        item_ids=items["item_ids"],
        item_titles=items["item_titles"],
        item_features=items["item_features"],
        feature_vocab=meta["feature_vocab"],
        model=model,
        overarch=overarch,
        item_cache=t["item_cache"].to(dev),
        ivf=ivf,
        bloom=bloom,
        active_ids=t["active_ids"].to(dev),
        hist_items=t["hist_items"].to(dev),
        hist_offsets=t["hist_offsets"].to(dev),
        fresh=fresh,
        fresh_ids=fresh_ids,
    )
