"""Component-level correctness tests for the paper's building blocks,
now expressed as nn.Module layers (Index as Model)."""

from __future__ import annotations

import torch

from silvertorch.index.quantize import QuantizedEmbeddings
from silvertorch.model import ValueModel, linear_coeffs
from silvertorch.model.layers import BloomIndexLayer


def test_int8_quantization_roundtrip():
    torch.manual_seed(0)
    emb = torch.randn(500, 32)
    q = QuantizedEmbeddings.quantize(emb)
    deq = q.dequantize()
    assert (deq - emb).abs().max() <= q.scale + 1e-6
    query = torch.randn(32)
    exact = emb @ query
    approx = q.scores(query, torch.arange(500))
    corr = torch.corrcoef(torch.stack([exact, approx]))[0, 1]
    assert corr > 0.99


def test_value_model_formula():
    vm = ValueModel("0.6 * love + 0.4 * engage")
    assert set(vm.referenced_tasks) == {"love", "engage"}
    scores = {"love": torch.tensor([1.0, 0.0]), "engage": torch.tensor([0.0, 2.0])}
    assert torch.allclose(vm.aggregate(scores), torch.tensor([0.6, 0.8]))


def test_linear_coeffs():
    assert linear_coeffs("0.6*love + 0.4*engage", ["engage", "love"]) == [0.4, 0.6]
    assert linear_coeffs("love * engage", ["engage", "love"]) is None
    assert linear_coeffs("max(love, engage)", ["engage", "love"]) is None


def test_bloom_layer_no_false_negatives(synthetic):
    bloom = BloomIndexLayer(synthetic.num_items, bits=512, hashes=5)
    bloom.fill_from_features(synthetic.item_features)
    ids = torch.arange(synthetic.num_items)
    for token in ["genre=G0", "genre=G3", "tier=A"]:
        truth = torch.tensor(
            [token in synthetic.item_features[i] for i in range(synthetic.num_items)]
        )
        groups = [bloom.token_bits(token).unsqueeze(0)]  # one OR-group, one term
        matched = bloom.match_groups(groups, ids)
        assert matched[truth].all()                  # no false negatives
        assert (matched & ~truth).sum().item() <= 1  # ~no false positives


def test_bloom_layer_and_of_or(synthetic):
    bloom = BloomIndexLayer(synthetic.num_items, bits=512, hashes=5)
    bloom.fill_from_features(synthetic.item_features)
    ids = torch.arange(synthetic.num_items)
    # (genre=G0 OR genre=G1) AND (tier=A)
    groups = [
        torch.stack([bloom.token_bits("genre=G0"), bloom.token_bits("genre=G1")]),
        torch.stack([bloom.token_bits("tier=A")]),
    ]
    keep = bloom.match_groups(groups, ids)
    for i in ids[keep].tolist():
        feats = synthetic.item_features[i]
        assert ("genre=G0" in feats or "genre=G1" in feats) and "tier=A" in feats


def test_ann_recall_vs_bruteforce(built_model):
    core = built_model.core
    cache = core.item_cache
    active = core.ann.cluster_items
    query = torch.randn(core.ann.dim)
    exact_scores = cache[active] @ query
    k = 20
    exact_top = set(active[torch.topk(exact_scores, k).indices].tolist())
    cand = core.ann.gather(core.ann.probe(query, core.ann.centroids.shape[0]))
    ann_ids, _ = core._score_topk(query, cand, k)
    overlap = len(exact_top & set(ann_ids.tolist())) / k
    assert overlap >= 0.7  # Int8 + clustering, all clusters probed


# ----------------------------- Index as Model fidelity -----------------------
def test_index_tensors_are_in_state_dict(built_model):
    """The paper's snapshot = 'all weight tensors and index tensors'."""
    keys = set(built_model.state_dict().keys())
    for k in [
        "core.ann.centroids", "core.ann.cluster_items", "core.ann.cluster_offsets",
        "core.bloom.signatures", "core.codes", "core.item_cache",
        "core.value_model.weights", "core.user_tower.user_table.weight",
    ]:
        assert k in keys, f"missing index/weight tensor {k} in state_dict"


def test_to_device_moves_index_buffers(built_model):
    """Moving the module moves every index buffer (no manual .to scattering)."""
    built_model.to("cpu")
    assert built_model.core.bloom.signatures.device.type == "cpu"
    assert built_model.core.codes.device.type == "cpu"
    if torch.backends.mps.is_available():
        built_model.to("mps")
        assert built_model.core.bloom.signatures.device.type == "mps"
        assert built_model.core.ann.centroids.device.type == "mps"


def test_vectorized_gather_matches_reference(built_model):
    """The device-resident gather equals a naive per-cluster loop."""
    ann = built_model.core.ann
    q = torch.randn(ann.dim)
    probe_ids = ann.probe(q, n_probe=5)
    ref = torch.cat([
        ann.cluster_items[int(ann.cluster_offsets[c]):int(ann.cluster_offsets[c + 1])]
        for c in probe_ids.tolist()
    ])
    assert torch.equal(ann.gather(probe_ids), ref)


def test_fused_score_kernel_matches_pytorch(built_model):
    """The native fused Int8 score equals PyTorch gather+matmul (when buildable)."""
    from silvertorch import kernels

    if not kernels.available():
        import pytest
        pytest.skip("no C++/CUDA toolchain (ninja/compiler) available")
    core = built_model.core
    cand = torch.randint(0, core.codes.shape[0], (256,), dtype=torch.int64)
    q = torch.randn(core.ann.dim)
    ref = (core.codes.index_select(0, cand).float() @ q) * float(core.code_scale)
    got = kernels.fused_score(core.codes, cand, q, float(core.code_scale))
    assert torch.allclose(ref, got, atol=1e-2)


def test_retrieval_core_is_scriptable(built_model):
    """'compiles the eager-mode SilverTorch model into a graph' — the retrieval
    core forward is torch.jit.script-able and matches eager output."""
    core = built_model.core
    scripted = torch.jit.script(core)
    groups: list[torch.Tensor] = []
    excl = torch.zeros(0, dtype=torch.int64)
    ids_e, sc_e = core(0, groups, excl, 8, 50, 10)
    ids_s, sc_s = scripted(0, groups, excl, 8, 50, 10)
    assert torch.equal(ids_e, ids_s)
    assert torch.allclose(sc_e, sc_s)
