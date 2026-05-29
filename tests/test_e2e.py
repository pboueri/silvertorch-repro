"""End-to-end tests: train -> publish -> serve -> recommend, plus streaming and
in-place model reload through the HTTP API."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from silvertorch.api.app import create_app
from silvertorch.index.snapshot import current_version, load_snapshot
from silvertorch.indexer.stream import emit_arrivals
from silvertorch.serving.predictor import Predictor

GROUPS = 6  # must match conftest.make_synthetic default


def _load_predictor(cfg):
    v = current_version(cfg.artifacts_dir)
    snap = load_snapshot(cfg.artifacts_dir, v, device="cpu")
    return Predictor(snap, cfg.index), snap


# ----------------------------------------------------------------- publishing
def test_full_publish_creates_loadable_snapshot(built_indexer, cfg):
    v = current_version(cfg.artifacts_dir)
    assert v is not None
    _, snap = _load_predictor(cfg)
    assert snap.num_items == 240
    assert snap.num_users == 120
    assert snap.ivf.num_clusters == cfg.index.n_clusters
    assert snap.active_ids.numel() == 240 - cfg.indexer.initial_holdout


# ----------------------------------------------------------------- serving
def test_recommend_returns_valid_results(built_indexer, cfg):
    pred, snap = _load_predictor(cfg)
    seen = set(snap.user_history(0))
    recs = pred.recommend(0, exclude_item_idx=seen, topk=10)
    assert 0 < len(recs) <= 10
    for r in recs:
        assert r.item_id in snap.item_ids
        assert math.isfinite(r.score)
        assert snap.item_ids.index(r.item_id) not in seen  # excluded seen


def test_recommendations_are_relevant(built_indexer, cfg):
    """Trained model should bias top-k toward the user's own group."""
    pred, snap = _load_predictor(cfg)
    fracs = []
    for u in range(snap.num_users):
        recs = pred.recommend(u, topk=10)
        if not recs:
            continue
        want = f"genre=G{u % GROUPS}"
        fracs.append(sum(want in r.features for r in recs) / len(recs))
    mean_frac = sum(fracs) / len(fracs)
    # Random baseline ≈ 1/GROUPS ≈ 0.17; learned model should far exceed it.
    assert mean_frac > 0.5, f"relevance too low: {mean_frac:.2f}"


def test_feature_filter_constrains_results(built_indexer, cfg):
    pred, snap = _load_predictor(cfg)
    recs = pred.recommend(0, filters={"genre": ["G2"]}, topk=20)
    assert recs, "filter removed everything unexpectedly"
    for r in recs:
        assert "genre=G2" in r.features  # negligible bloom FP at 512 bits


# ----------------------------------------------------------------- streaming
def test_streaming_fresh_index_serves_new_items(built_indexer, cfg):
    arrivals = emit_arrivals(cfg, n=cfg.indexer.initial_holdout)
    assert arrivals
    v_old = current_version(cfg.artifacts_dir)
    v_new = built_indexer.stream_pass()
    assert v_new is not None and v_new != v_old

    pred, snap = _load_predictor(cfg)
    assert snap.fresh is not None and snap.fresh_ids.numel() == len(arrivals)

    # At least some fresh items should be recommendable across users.
    fresh_set = set(snap.fresh_ids.tolist())
    seen_fresh = 0
    for u in range(snap.num_users):
        recs = pred.recommend(u, topk=20)
        for r in recs:
            if r.source == "fresh":
                seen_fresh += 1
    assert seen_fresh > 0, "no fresh items surfaced via the fresh index"


def test_full_publish_absorbs_fresh_into_main(built_indexer, cfg):
    emit_arrivals(cfg, n=10)
    built_indexer.stream_pass()
    _, snap_before = _load_predictor(cfg)
    n_fresh = snap_before.fresh_ids.numel()
    assert n_fresh > 0

    built_indexer.full_publish()  # should fold fresh into active, clear fresh
    _, snap_after = _load_predictor(cfg)
    assert snap_after.fresh is None
    assert snap_after.active_ids.numel() == snap_before.active_ids.numel() + n_fresh


# ----------------------------------------------------------------- HTTP API
def test_api_status_and_recommend(built_indexer, cfg):
    app = create_app(cfg)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["ready"] and st["num_items"] == 240

        r = client.get("/api/recommend", params={"user": "0"}).json()
        assert r["results"] and "item_id" in r["results"][0]

        bad = client.get("/api/recommend", params={"user": "99999"})
        assert bad.status_code == 400


def test_api_renders_html(built_indexer, cfg):
    app = create_app(cfg)
    with TestClient(app) as client:
        html = client.get("/", params={"user": "0"}).text
        assert "SilverTorch" in html
        assert "recommendations" in html.lower()


def test_api_hot_reload_in_place(built_indexer, cfg):
    app = create_app(cfg)
    with TestClient(app) as client:
        v1 = client.get("/api/status").json()["version"]
        # Publish a new snapshot via streaming, then ask the API to reload.
        emit_arrivals(cfg, n=10)
        v2 = built_indexer.stream_pass()
        assert v2 != v1
        loaded = client.post("/admin/reload", json={"version": v2}).json()
        assert loaded["loaded"] == v2
        assert client.get("/api/status").json()["version"] == v2
