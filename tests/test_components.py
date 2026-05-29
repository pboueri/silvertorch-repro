"""Component-level correctness tests for the paper's building blocks."""

from __future__ import annotations

import torch

from silvertorch.index.bloom import BloomIndex, Term, predicate_from_filters
from silvertorch.index.codesign import filter_then_probe, probe_then_filter
from silvertorch.index.quantize import QuantizedEmbeddings
from silvertorch.model import ValueModel


def test_int8_quantization_roundtrip():
    torch.manual_seed(0)
    emb = torch.randn(500, 32)
    q = QuantizedEmbeddings.quantize(emb)
    deq = q.dequantize()
    # Every value within one quantization step of the original.
    assert (deq - emb).abs().max() <= q.scale + 1e-6
    # Inner products preserved up to quantization noise.
    query = torch.randn(32)
    exact = emb @ query
    approx = q.scores(query, torch.arange(500))
    corr = torch.corrcoef(torch.stack([exact, approx]))[0, 1]
    assert corr > 0.99


def test_value_model_formula():
    vm = ValueModel("0.6 * love + 0.4 * engage")
    assert set(vm.referenced_tasks) == {"love", "engage"}
    scores = {"love": torch.tensor([1.0, 0.0]), "engage": torch.tensor([0.0, 2.0])}
    out = vm.aggregate(scores)
    assert torch.allclose(out, torch.tensor([0.6, 0.8]))


def test_value_model_functions():
    vm = ValueModel("max(love, engage)")
    scores = {"love": torch.tensor([1.0, 0.5]), "engage": torch.tensor([0.2, 0.9])}
    assert torch.allclose(vm.aggregate(scores), torch.tensor([1.0, 0.9]))


def test_bloom_no_false_negatives(synthetic):
    bloom = BloomIndex.build(synthetic.item_features, bits=512, hashes=5)
    all_ids = torch.arange(synthetic.num_items)
    for token_list in [["genre=G0"], ["genre=G3"], ["tier=A"]]:
        token = token_list[0]
        truth = torch.tensor(
            [token in synthetic.item_features[i] for i in range(synthetic.num_items)]
        )
        matched = Term(token).eval(bloom, all_ids)
        # No false negatives: everything that truly has the token is matched.
        assert (matched[truth]).all()
        # Low false-positive rate with 512 bits and few features.
        fp = (matched & ~truth).sum().item()
        assert fp <= 1


def test_bloom_and_or_filters(synthetic):
    bloom = BloomIndex.build(synthetic.item_features, bits=512, hashes=5)
    pred = predicate_from_filters({"genre": ["G0", "G1"], "tier": ["A"]})
    ids = torch.arange(synthetic.num_items)
    keep = bloom.match(pred, ids)
    for i in ids[keep].tolist():
        feats = synthetic.item_features[i]
        assert ("genre=G0" in feats or "genre=G1" in feats) and "tier=A" in feats


def test_codesign_probe_then_filter_equivalence(built_indexer):
    """Algorithm 1 claim: Probe-then-Filter == Filter-then-Probe."""
    snap_ivf = built_indexer.main_ivf
    bloom = built_indexer.bloom
    query = built_indexer.item_cache[built_indexer.active[0]]  # arbitrary query
    pred = predicate_from_filters({"genre": ["G0", "G2"]})
    a_ids, _ = probe_then_filter(snap_ivf, bloom, query, pred, n_probe=4, topk=50)
    b_ids, _ = filter_then_probe(snap_ivf, bloom, query, pred, n_probe=4, topk=50)
    assert sorted(a_ids.tolist()) == sorted(b_ids.tolist())


def test_ivf_recall_vs_bruteforce(built_indexer):
    """IVF top-k (Int8) overlaps strongly with exact dot-product top-k."""
    ivf = built_indexer.main_ivf
    cache = built_indexer.item_cache
    active = torch.tensor(built_indexer.active)
    query = torch.randn(ivf.dim)
    # Exact top-k over active items (float dot product).
    exact_scores = cache[active] @ query
    k = 20
    exact_top = set(active[torch.topk(exact_scores, k).indices].tolist())
    ann_ids, _ = ivf.search(query, n_probe=ivf.num_clusters, topk=k)
    overlap = len(exact_top & set(ann_ids.tolist())) / k
    assert overlap >= 0.7  # Int8 + clustering, all clusters probed
