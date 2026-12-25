"""Exact reductions and fallback tests. No production weights or network required."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import transformers
from s2aff.v2 import _fixed, retriever, serving
from torch.nn import functional as F
from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3Model


@pytest.mark.parametrize("k", [8, 12])
def test_batched_segments_match_individual_reductions(k):
    gen = torch.Generator().manual_seed(93)
    index = object.__new__(retriever.Index)
    index.matrix = F.normalize(torch.randn((79, 1024), generator=gen))
    index._fixed_shapes = True
    counts = [0, 2, 3, 12, 0, 2] * 8
    vectors = F.normalize(torch.randn((len(counts) + sum(counts), 1024), generator=gen))
    vectors[1].zero_()  # Exact tie. The batched topk index order is not an acceptable tie breaker.
    expected = index._top(vectors[: len(counts)], 50)
    at = len(counts)
    for i, n in enumerate(counts):
        if n:
            _, expected[i] = retriever.merge_rr(vectors[i] @ index.matrix.T, vectors[at : at + n] @ index.matrix.T, 50)
            at += n
    with patch.object(retriever, "merge_rr", wraps=retriever.merge_rr) as original:
        actual = index._round_robin(vectors, counts, k, 50)
    assert 0 < original.call_count < sum(n > 0 for n in counts)
    assert actual == [r[:k] for r in expected]


@pytest.mark.parametrize("k", [8, 12])
def test_guard_rejects_close_full_segment_and_cross_segment_choices(k):
    ranks = list(range(50))
    values = [1.0 - j / 100 for j in ranks]
    near = values.copy()
    near[1] = near[0] - 0.0002
    full = (values, ranks)
    a = (values, list(range(4, 54)))
    b = ([v - 0.002 for v in values], list(range(8, 58)))
    # Two segments select the same document. The higher score wins and both advance.
    assert retriever._stable_rr(full, [a, b, a], k) == [0, 1, 2, 3, 4, 8, 5, 9, 6, 7, 10, 11][:k]
    assert retriever._stable_rr((near, ranks), [a, b], k) is None
    assert retriever._stable_rr(full, [(near, a[1]), b], k) is None
    assert retriever._stable_rr(full, [a, (values, b[1])], k) is None
    tail = values.copy()
    tail[7] = tail[6]
    assert retriever._stable_rr((tail, ranks), [a, a], k) is None


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="pinned CUDA stack")
@pytest.mark.parametrize("stage", ["retriever", "mmbert", "qwen"])
@torch.inference_mode()
def test_real_width_fixed_graph_matches_stock_without_mutations(stage):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    torch.manual_seed(2288)
    retrieval = stage == "retriever"
    if stage == "mmbert":
        cfg = ModernBertConfig(
            vocab_size=64,
            pad_token_id=0,
            hidden_size=768,
            intermediate_size=1152,
            num_attention_heads=12,
            num_hidden_layers=2,
            local_attention=32,
            reference_compile=False,
            attn_implementation="sdpa",
        )
        model = ModernBertModel(cfg)
    else:
        width = 1024 if retrieval else 2048
        cfg = Qwen3Config(
            vocab_size=64,
            pad_token_id=0,
            hidden_size=width,
            intermediate_size=width * 3,
            num_attention_heads=16,
            num_key_value_heads=8,
            num_hidden_layers=1,
            head_dim=128,
            use_cache=False,
            attn_implementation="sdpa",
        )
        model = Qwen3Model(cfg)
    model.eval().to(device="cuda", dtype=torch.float32 if retrieval else torch.float16)
    original = {n: (p.data_ptr(), p.dtype) for n, p in model.named_parameters()}
    # Include a deployed full tile as well as a small tile on which merged
    # projections can provoke a different cuBLAS reduction.
    real_shape = {"retriever": (64, 32), "mmbert": (16, 256), "qwen": (1, 512)}[stage]
    shapes = frozenset({(2, 64), real_shape})
    graphs = serving._EncoderGraphs(model, shapes, retrieval=retrieval)
    try:
        assert graphs._optimized is not None
        for height, width in sorted(shapes):
            for _ in range(2):
                ids = torch.randint(1, 64, (height, width), device="cuda")
                lengths = torch.randint(9, width, (height,), device="cuda")
                mask = torch.arange(width, device="cuda") < lengths[:, None]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=retrieval, cache_enabled=False):
                    expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
                actual = graphs.replay(model, ids, mask)
                assert actual is not None and torch.equal(expected, actual)
                entry = graphs._cache[height, width]
                assert entry is not None and entry.optimized
        # A failed equivalence check must use the reference graph for this bucket.
        bad = serving._EncoderGraphs(model, shapes, retrieval=retrieval)
        try:
            bad._optimized = lambda tokens, attention: torch.zeros_like(expected)
            restored = bad.replay(model, ids, mask)
            entry = bad._cache[height, width]
            assert entry is not None and not entry.optimized
            assert restored is not None and torch.equal(expected, restored)
        finally:
            bad.close()
    finally:
        graphs.close()
    assert graphs._optimized is None
    assert original == {n: (p.data_ptr(), p.dtype) for n, p in model.named_parameters()}
    assert all("forward" not in vars(layer) for layer in model.modules())


def test_no_cuda_kernel_import_for_cpu(monkeypatch):
    model = Qwen3Model(
        Qwen3Config(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=1,
        )
    )
    assert _fixed.prepare(model, retrieval=False) is None
    monkeypatch.setattr(torch.version, "cuda", None)
    assert _fixed.prepare(model, retrieval=False) is None
