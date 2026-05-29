"""Indexer: the offline publish flow (the "model composer") + streaming updates.

This is the *separate process* from serving. It owns two operations:

* ``full_publish`` — the paper's publish flow: compute item embeddings, Int8-
  quantize, KMeans++ the IVF routing, build the Bloom signatures, **compose them
  with the trained towers into a single ``SilverTorchModel``**, bump the version,
  and tell the API to hot-reload. Folds any streamed items into the main index.
* ``stream_pass`` — applies pending arrivals into the *fresh index* (same layout,
  independently updated) and re-composes a snapshot without a full rebuild.

The heavy main-index artifacts (item cache, Int8 codes, centroids, bloom
signatures, history) are built once and cached in memory; a stream pass only
rebuilds the small fresh routing and re-assembles the model around the cache.

Item lifecycle: items start either in the **main** index (``active``) or in a
**holdout** pool (known to the model but not yet "arrived"). ``stream-emit``
moves holdout items into ``fresh``; the next ``full_publish`` absorbs ``fresh``.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import torch

from ..config import Config
from ..data import get_loader
from ..data.base import Dataset
from ..index.ivf import build_ivf_routing
from ..index.quantize import QuantizedEmbeddings
from ..index.snapshot import new_version, save_snapshot, set_current_version
from ..model import OverArchLayer, RetrievalCore, SilverTorchModel, TwoTowerModel, linear_coeffs

WEIGHTS_FILE = "model_weights.pt"
STATE_FILE = "indexer_state.json"


class Indexer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ds: Dataset | None = None
        self.model: TwoTowerModel | None = None
        self.overarch: OverArchLayer | None = None
        # Cached main-index artifacts (reused across stream passes).
        self.item_cache: torch.Tensor | None = None
        self.codes: torch.Tensor | None = None
        self.code_scale: float = 1.0
        self.bloom_sig: torch.Tensor | None = None
        self.main_centroids: torch.Tensor | None = None
        self.main_items: torch.Tensor | None = None
        self.main_offsets: torch.Tensor | None = None
        self.hist_items: torch.Tensor | None = None
        self.hist_offsets: torch.Tensor | None = None
        self.value_weights: torch.Tensor | None = None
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
                self.overarch = OverArchLayer(self.cfg.model)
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
        """Compute and cache the heavy artifacts shared across stream passes."""
        assert self.model is not None and self.ds is not None
        dev = self.cfg.device
        ic = self.cfg.index
        self.item_cache = self.model.all_item_embeddings().to(dev)
        quant = QuantizedEmbeddings.quantize(self.item_cache)
        self.codes, self.code_scale = quant.codes, quant.scale

        active_t = torch.tensor(self.active, dtype=torch.long, device=dev)
        c, items, offs = build_ivf_routing(
            self.item_cache, active_t, ic.n_clusters, ic.kmeans_iters, self.cfg.data.seed
        )
        self.main_centroids, self.main_items, self.main_offsets = c, items, offs

        # Bloom signatures (built once via a throwaway layer).
        from ..model.layers import BloomIndexLayer

        bloom = BloomIndexLayer(self.ds.num_items, ic.bloom_bits, ic.bloom_hashes)
        bloom.fill_from_features(self.ds.item_features)
        self.bloom_sig = bloom.signatures

        # Value Model weights (must be linear in tasks for the in-model core).
        coeffs = linear_coeffs(self.cfg.model.value_model_formula, self.cfg.model.tasks)
        if coeffs is None:
            raise ValueError(
                "value_model_formula must be a linear blend of tasks for the "
                f"in-model Value Model; got {self.cfg.model.value_model_formula!r}"
            )
        self.value_weights = torch.tensor(coeffs, dtype=torch.float32)

        self._build_history()

    def _build_history(self) -> None:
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

    def _compose(self) -> SilverTorchModel:
        """Assemble a SilverTorchModel from cached artifacts + current fresh set."""
        assert self.ds and self.model and self.overarch
        assert self.item_cache is not None and self.main_centroids is not None
        dev = self.cfg.device
        cfg, ic = self.cfg.model, self.cfg.index

        # Fresh routing (small; rebuilt each stream pass).
        if self.fresh:
            fresh_t = torch.tensor(self.fresh, dtype=torch.long, device=dev)
            n_fresh_clusters = max(1, min(8, len(self.fresh)))
            fc, fitems, foffs = build_ivf_routing(
                self.item_cache, fresh_t, n_fresh_clusters, ic.kmeans_iters,
                self.cfg.data.seed + 1,
            )
        else:
            fc = fitems = foffs = None
            n_fresh_clusters = 0

        core = RetrievalCore(
            num_users=self.ds.num_users,
            num_items=self.ds.num_items,
            cfg=cfg,
            num_clusters=int(self.main_centroids.shape[0]),
            num_active=int(self.main_items.shape[0]),
            num_fresh_clusters=n_fresh_clusters,
            num_fresh=len(self.fresh),
            bloom_bits=ic.bloom_bits,
            bloom_hashes=ic.bloom_hashes,
        )
        core.user_tower.load_state_dict(self.model.user_tower.state_dict())
        core.overarch.load_state_dict(self.overarch.state_dict())
        core.bloom.signatures.copy_(self.bloom_sig)
        core.ann.centroids.copy_(self.main_centroids)
        core.ann.cluster_items.copy_(self.main_items)
        core.ann.cluster_offsets.copy_(self.main_offsets)
        if fc is not None:
            core.fresh.centroids.copy_(fc)
            core.fresh.cluster_items.copy_(fitems)
            core.fresh.cluster_offsets.copy_(foffs)
        core.codes.copy_(self.codes)
        core.code_scale.fill_(self.code_scale)
        core.item_cache.copy_(self.item_cache)
        core.value_model.weights.copy_(self.value_weights)

        model = SilverTorchModel(
            core=core,
            model_cfg=cfg,
            index_cfg=ic,
            num_users=self.ds.num_users,
            item_ids=self.ds.item_ids,
            item_titles=self.ds.item_titles,
            item_features=self.ds.item_features,
            feature_vocab=self.ds.feature_vocab,
            hist_nnz=int(self.hist_items.shape[0]),
        )
        model.hist_items.copy_(self.hist_items)
        model.hist_offsets.copy_(self.hist_offsets)
        return model.to(dev).eval()

    def _publish(self, version: str) -> str:
        model = self._compose()
        save_snapshot(model, self.cfg.artifacts_dir, version)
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
        if self.fresh:  # absorb streamed items into the main index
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
        if self.main_centroids is None:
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


# Imported late to avoid a heavy import at module load when only serving.
from ..train import train  # noqa: E402
