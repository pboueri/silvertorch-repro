"""Shared test fixtures.

A small *synthetic* dataset with clear group structure (users and items belong
to one of G groups; positives connect same-group users/items) so the trained
model learns real signal — letting the e2e tests assert relevance, filtering,
ANN recall, and streaming without downloading MovieLens.
"""

from __future__ import annotations

import numpy as np
import pytest

from silvertorch.config import Config
from silvertorch.data.base import Dataset


def make_synthetic(
    num_users: int = 120,
    num_items: int = 240,
    groups: int = 6,
    pos_per_user: int = 16,
    seed: int = 7,
) -> Dataset:
    rng = np.random.default_rng(seed)
    item_group = np.array([i % groups for i in range(num_items)])
    user_group = np.array([u % groups for u in range(num_users)])

    item_ids = [f"item{i}" for i in range(num_items)]
    item_titles = [f"Item {i} (group {item_group[i]})" for i in range(num_items)]
    # Genre token encodes the group; a second token adds a secondary attribute.
    item_features = [
        [f"genre=G{item_group[i]}", f"tier={'A' if i % 2 == 0 else 'B'}"]
        for i in range(num_items)
    ]
    feature_vocab = {
        "genre": [f"G{g}" for g in range(groups)],
        "tier": ["A", "B"],
    }

    u_list, i_list, r_list = [], [], []
    for u in range(num_users):
        g = user_group[u]
        same = np.where(item_group == g)[0]
        chosen = rng.choice(same, size=min(pos_per_user, len(same)), replace=False)
        for it in chosen:
            u_list.append(u)
            i_list.append(int(it))
            r_list.append(float(rng.choice([4.0, 4.5, 5.0])))
        # a few cross-group low ratings (negatives-ish)
        other = np.where(item_group != g)[0]
        for it in rng.choice(other, size=4, replace=False):
            u_list.append(u)
            i_list.append(int(it))
            r_list.append(2.0)

    return Dataset(
        name="synthetic",
        num_users=num_users,
        num_items=num_items,
        user_ids=[str(u) for u in range(num_users)],
        item_ids=item_ids,
        item_titles=item_titles,
        item_features=item_features,
        feature_vocab=feature_vocab,
        inter_user=np.array(u_list, dtype=np.int64),
        inter_item=np.array(i_list, dtype=np.int64),
        inter_rating=np.array(r_list, dtype=np.float32),
    )


def make_config(tmp_path) -> Config:
    cfg = Config()
    cfg.device = "cpu"  # deterministic across machines
    cfg.artifacts_dir = tmp_path / "artifacts"
    cfg.events_path = cfg.artifacts_dir / "stream_events.jsonl"
    cfg.data.name = "synthetic"
    cfg.data.max_interactions = None
    cfg.model.emb_dim = 24
    cfg.model.tasks = ["engage", "love"]
    cfg.model.task_thresholds = {"engage": 3.5, "love": 4.5}
    cfg.model.overarch_hidden = [32]
    cfg.model.value_model_formula = "0.6 * love + 0.4 * engage"
    cfg.train.epochs = 10
    cfg.train.batch_size = 256
    cfg.index.n_clusters = 8
    cfg.index.n_probe = 8
    cfg.index.kmeans_iters = 10
    cfg.index.ann_topk = 200
    cfg.index.bloom_bits = 512
    cfg.index.bloom_hashes = 5
    cfg.index.final_topk = 20
    cfg.indexer.initial_holdout = 24
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def synthetic() -> Dataset:
    return make_synthetic()


@pytest.fixture
def cfg(tmp_path) -> Config:
    return make_config(tmp_path)


@pytest.fixture
def built_indexer(cfg, synthetic):
    """An Indexer with the synthetic dataset injected and one full publish done."""
    from silvertorch.indexer.publish import Indexer

    idx = Indexer(cfg)
    idx.ds = synthetic  # inject; skips download
    idx.full_publish()
    return idx


@pytest.fixture
def built_model(built_indexer, cfg):
    """The published SilverTorchModel, loaded from the snapshot."""
    from silvertorch.index.snapshot import current_version, load_snapshot

    v = current_version(cfg.artifacts_dir)
    return load_snapshot(cfg.artifacts_dir, v, device="cpu")
