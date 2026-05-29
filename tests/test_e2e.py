"""End-to-end tests: train -> publish -> serve -> recommend, plus streaming and
in-place model reload through the HTTP API."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from silvertorch.api.app import create_app
from silvertorch.index.snapshot import current_version, load_snapshot
from silvertorch.indexer.stream import emit_arrivals

GROUPS = 6  # must match conftest.make_synthetic default


def _load(cfg):
    v = current_version(cfg.artifacts_dir)
    return load_snapshot(cfg.artifacts_dir, v, device="cpu")


# ----------------------------------------------------------------- publishing
def test_full_publish_creates_loadable_snapshot(built_indexer, cfg):
    m = _load(cfg)
    assert m.num_items == 240 and m.num_users == 120
    assert m.core.ann.centroids.shape[0] == cfg.index.n_clusters
    assert m.n_active == 240 - cfg.indexer.initial_holdout


# ----------------------------------------------------------------- serving
def test_recommend_returns_valid_results(built_model):
    seen = set(built_model.user_history(0))
    recs = built_model.recommend(0, exclude_item_idx=seen, topk=10)
    assert 0 < len(recs) <= 10
    for r in recs:
        assert r.item_id in built_model.item_ids
        assert math.isfinite(r.score)
        assert built_model.item_ids.index(r.item_id) not in seen


def test_recommendations_are_relevant(built_model):
    fracs = []
    for u in range(built_model.num_users):
        recs = built_model.recommend(u, topk=10)
        if not recs:
            continue
        want = f"genre=G{u % GROUPS}"
        fracs.append(sum(want in r.features for r in recs) / len(recs))
    mean_frac = sum(fracs) / len(fracs)
    assert mean_frac > 0.5, f"relevance too low: {mean_frac:.2f}"


def test_feature_filter_constrains_results(built_model):
    recs = built_model.recommend(0, filters={"genre": ["G2"]}, topk=20)
    assert recs, "filter removed everything unexpectedly"
    for r in recs:
        assert "genre=G2" in r.features


# ----------------------------------------------------------------- streaming
def test_streaming_fresh_index_serves_new_items(built_indexer, cfg):
    arrivals = emit_arrivals(cfg, n=cfg.indexer.initial_holdout)
    assert arrivals
    v_old = current_version(cfg.artifacts_dir)
    v_new = built_indexer.stream_pass()
    assert v_new is not None and v_new != v_old

    m = _load(cfg)
    assert m.n_fresh == len(arrivals)
    seen_fresh = 0
    for u in range(m.num_users):
        for r in m.recommend(u, topk=20):
            if r.source == "fresh":
                seen_fresh += 1
    assert seen_fresh > 0, "no fresh items surfaced via the fresh index"


def test_full_publish_absorbs_fresh_into_main(built_indexer, cfg):
    emit_arrivals(cfg, n=10)
    built_indexer.stream_pass()
    m_before = _load(cfg)
    n_fresh = m_before.n_fresh
    assert n_fresh > 0

    built_indexer.full_publish()
    m_after = _load(cfg)
    assert m_after.n_fresh == 0
    assert m_after.n_active == m_before.n_active + n_fresh


# ----------------------------------------------------------------- HTTP API
def test_api_status_and_recommend(built_indexer, cfg):
    with TestClient(create_app(cfg)) as client:
        st = client.get("/api/status").json()
        assert st["ready"] and st["num_items"] == 240
        r = client.get("/api/recommend", params={"user": "0"}).json()
        assert r["results"] and "item_id" in r["results"][0]
        assert client.get("/api/recommend", params={"user": "99999"}).status_code == 400


def test_api_renders_html(built_indexer, cfg):
    with TestClient(create_app(cfg)) as client:
        html = client.get("/", params={"user": "0"}).text
        assert "SilverTorch" in html
        assert "recommendations" in html.lower()


def test_api_hot_reload_in_place(built_indexer, cfg):
    with TestClient(create_app(cfg)) as client:
        v1 = client.get("/api/status").json()["version"]
        emit_arrivals(cfg, n=10)
        v2 = built_indexer.stream_pass()
        assert v2 != v1
        assert client.post("/admin/reload", json={"version": v2}).json()["loaded"] == v2
        assert client.get("/api/status").json()["version"] == v2
