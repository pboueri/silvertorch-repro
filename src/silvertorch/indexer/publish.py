"""Indexer: the offline publish flow + streaming fresh-index updates.

This is the *separate process* from serving. It owns two operations:

* ``full_publish`` — the paper's publish flow: compute item embeddings, Int8-
  quantize, KMeans++ the IVF index, build the Bloom index, compose a snapshot,
  bump the version, and tell the API to hot-reload. Folds any streamed items
  into the main index.
* ``stream_pass`` — applies pending streaming arrivals into a *fresh index*
  (same layout, independently updated) and publishes a new snapshot without a
  full rebuild, so new items become servable quickly.

To keep streaming cheap, the heavy main-index tensors are built once and kept in
memory; a stream pass only rebuilds the small fresh index.

Item lifecycle: items start either in the **main** index (``active``) or in a
**holdout** pool (known to the model but not yet "arrived"). ``stream-emit``
moves holdout items into ``fresh``; the next ``full_publish`` absorbs ``fresh``
into ``active``.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import torch

from ..config import Config
from ..data import get_loader
from ..data.base import Dataset
from ..index.bloom import BloomIndex
from ..index.ivf import IVFIndex
from ..index.quantize import QuantizedEmbeddings
from ..index.snapshot import (
    Snapshot,
    new_version,
    save_snapshot,
    set_current_version,
    snapshot_dir,
)
from ..model import OverArch, TwoTowerModel
from ..train import train

WEIGHTS_FILE = "model_weights.pt"
STATE_FILE = "indexer_state.json"


class Indexer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ds: Dataset | None = None
        self.model: TwoTowerModel | None = None
        self.overarch: OverArch | None = None
        # In-memory built main components (reused across stream passes).
        self.item_cache: torch.Tensor | None = None
        self.quant: QuantizedEmbeddings | None = None
        self.main_ivf: IVFIndex | None = None
        self.bloom: BloomIndex | None = None
        self.hist_items: torch.Tensor | None = None
        self.hist_offsets: torch.Tensor | None = None
        # Item lifecycle sets (global ids).
        self.active: list[int] = []
        self.holdout: list[int] = []
        self.fresh: list[int] = []

    # ------------------------------------------------------------- bootstrap
    def _weights_path(self) -> Path:
        return self.cfg.artifacts_dir / WEIGHTS_FILE

    def _state_path(self) -> Path:
        return self.cfg.artifacts_dir / STATE_FILE

    def load_data(self) -> None:
        if self.ds is None:
            self.ds = get_loader(self.cfg.data).load()

    def ensure_trained(self) -> None:
        """Train once and cache weights; reuse on subsequent indexer runs."""
        if self.model is not None and self.overarch is not None:
            return
        self.load_data()
        assert self.ds is not None
        wp = self._weights_path()
        fingerprint = {
            "num_users": self.ds.num_users,
            "num_items": self.ds.num_items,
            "emb_dim": self.cfg.model.emb_dim,
            "tasks": list(self.cfg.model.tasks),
            "dataset": self.cfg.data.name,
        }
        if wp.exists():
            blob = torch.load(wp, map_location=self.cfg.device, weights_only=False)
            if blob.get("fingerprint") == fingerprint:
                print(f"[indexer] loading cached weights {wp}")
                self.model = TwoTowerModel(self.ds.num_users, self.ds.num_items, self.cfg.model)
                self.model.load_state_dict(blob["model_state"])
                self.overarch = OverArch(self.cfg.model)
                self.overarch.load_state_dict(blob["overarch_state"])
                self.model.to(self.cfg.device).eval()
                self.overarch.to(self.cfg.device).eval()
                return
            print(
                f"[indexer] cached weights at {wp} don't match current config "
                f"(dataset/dims/tasks changed) — retraining."
            )
        self.model, self.overarch = train(self.ds, self.cfg)
        torch.save(
            {
                "fingerprint": fingerprint,
                "model_state": self.model.state_dict(),
                "overarch_state": self.overarch.state_dict(),
            },
            wp,
        )
        print(f"[indexer] cached weights -> {wp}")

    def _load_state(self) -> None:
        sp = self._state_path()
        if sp.exists():
            s = json.loads(sp.read_text())
            self.active = s["active"]
            self.holdout = s["holdout"]
            self.fresh = s["fresh"]
        else:
            assert self.ds is not None
            g = torch.Generator().manual_seed(self.cfg.data.seed)
            perm = torch.randperm(self.ds.num_items, generator=g).tolist()
            h = min(self.cfg.indexer.initial_holdout, self.ds.num_items // 4)
            self.holdout = perm[:h]
            self.active = perm[h:]
            self.fresh = []
            self._save_state()

    def _save_state(self) -> None:
        self._state_path().write_text(
            json.dumps({"active": self.active, "holdout": self.holdout, "fresh": self.fresh})
        )

    # ------------------------------------------------------------- build
    def _build_main(self) -> None:
        assert self.model is not None and self.ds is not None
        dev = self.cfg.device
        self.item_cache = self.model.all_item_embeddings().to(dev)
        self.quant = QuantizedEmbeddings.quantize(self.item_cache)
        active_t = torch.tensor(self.active, dtype=torch.long, device=dev)
        self.main_ivf = IVFIndex.build(
            self.item_cache, active_t, self.cfg.index.n_clusters,
            self.cfg.index.kmeans_iters, self.cfg.index.int8, self.cfg.data.seed,
            quant=self.quant,
        )
        self.bloom = BloomIndex.build(
            self.ds.item_features, self.cfg.index.bloom_bits, self.cfg.index.bloom_hashes
        )
        self._build_history()

    def _build_history(self) -> None:
        """CSR of each user's positive item history (for exclude-seen + UI)."""
        assert self.ds is not None
        thr = min(self.cfg.model.task_thresholds[t] for t in self.cfg.model.tasks)
        mask = self.ds.inter_rating >= thr
        u = torch.from_numpy(self.ds.inter_user[mask]).to(torch.long)
        i = torch.from_numpy(self.ds.inter_item[mask]).to(torch.long)
        order = torch.argsort(u, stable=True)
        u_sorted, i_sorted = u[order], i[order]
        counts = torch.bincount(u_sorted, minlength=self.ds.num_users)
        offsets = torch.zeros(self.ds.num_users + 1, dtype=torch.long)
        offsets[1:] = torch.cumsum(counts, dim=0)
        self.hist_items = i_sorted
        self.hist_offsets = offsets

    def _build_fresh(self) -> IVFIndex | None:
        if not self.fresh:
            return None
        assert self.item_cache is not None and self.quant is not None
        dev = self.cfg.device
        fresh_t = torch.tensor(self.fresh, dtype=torch.long, device=dev)
        n_clusters = max(1, min(8, len(self.fresh)))
        return IVFIndex.build(
            self.item_cache, fresh_t, n_clusters, self.cfg.index.kmeans_iters,
            self.cfg.index.int8, self.cfg.data.seed + 1, quant=self.quant,
        )

    def _compose(self, version: str) -> Snapshot:
        assert self.ds and self.model and self.overarch
        assert self.item_cache is not None and self.main_ivf and self.bloom
        dev = self.cfg.device
        fresh_ivf = self._build_fresh()
        return Snapshot(
            version=version,
            model_cfg=self.cfg.model,
            num_users=self.ds.num_users,
            item_ids=self.ds.item_ids,
            item_titles=self.ds.item_titles,
            item_features=self.ds.item_features,
            feature_vocab=self.ds.feature_vocab,
            model=self.model,
            overarch=self.overarch,
            item_cache=self.item_cache,
            ivf=self.main_ivf,
            bloom=self.bloom,
            active_ids=torch.tensor(self.active, dtype=torch.long, device=dev),
            hist_items=self.hist_items,
            hist_offsets=self.hist_offsets,
            fresh=fresh_ivf,
            fresh_ids=(
                torch.tensor(self.fresh, dtype=torch.long, device=dev) if self.fresh else None
            ),
        )

    def _publish(self, version: str) -> str:
        snap = self._compose(version)
        save_snapshot(snap, self.cfg.artifacts_dir)
        set_current_version(self.cfg.artifacts_dir, version)
        self._prune(keep=3)
        notify_api(self.cfg, version)
        return version

    def _prune(self, keep: int) -> None:
        snaps_dir = self.cfg.artifacts_dir / "snapshots"
        if not snaps_dir.exists():
            return
        versions = sorted(
            (p for p in snaps_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )
        for p in versions[:-keep]:
            for f in p.iterdir():
                f.unlink()
            p.rmdir()

    # ------------------------------------------------------------- operations
    def full_publish(self) -> str:
        self.ensure_trained()
        self._load_state()
        # Absorb streamed items into the main index.
        if self.fresh:
            self.active = sorted(set(self.active) | set(self.fresh))
            self.fresh = []
        self._build_main()
        self._save_state()
        version = new_version()
        print(f"[indexer] full publish {version}: {len(self.active)} active items")
        return self._publish(version)

    def stream_pass(self) -> str | None:
        """Apply pending arrivals into the fresh index and publish."""
        self.ensure_trained()
        self._load_state()
        if self.main_ivf is None:
            self._build_main()
        arrivals = self._drain_events()
        if not arrivals:
            return None
        self.fresh = sorted(set(self.fresh) | set(arrivals))
        self._save_state()
        version = new_version()
        print(f"[indexer] stream pass {version}: +{len(arrivals)} fresh ({len(self.fresh)} total)")
        return self._publish(version)

    def _drain_events(self) -> list[int]:
        """Read & remove arrival events; return holdout ids that have 'arrived'."""
        ep = self.cfg.events_path
        if not ep.exists():
            return []
        lines = [ln for ln in ep.read_text().splitlines() if ln.strip()]
        ep.write_text("")  # consume
        arrivals: list[int] = []
        holdset = set(self.holdout)
        for ln in lines:
            ev = json.loads(ln)
            iid = int(ev.get("item_idx", -1))
            if iid in holdset:
                arrivals.append(iid)
                holdset.discard(iid)
        self.holdout = sorted(holdset)
        return arrivals


def notify_api(cfg: Config, version: str) -> None:
    url = cfg.serve.api_base_url.rstrip("/") + "/admin/reload"
    try:
        httpx.post(url, json={"version": version}, timeout=5.0)
        print(f"[indexer] notified API to load {version}")
    except Exception as e:  # API may not be running; that's fine.
        print(f"[indexer] could not notify API ({e}); it will pick up CURRENT on next read")


def publish_once(cfg: Config) -> str:
    return Indexer(cfg).full_publish()
