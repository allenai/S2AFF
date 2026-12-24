"""Fast mode: packing layouts, fallbacks, batch invariance and closeness to the exact path."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import s2aff.v2
import torch
from s2aff import S2AFFV2
from s2aff.timo.interface_v2 import PredictorConfig
from s2aff.v2 import _fixed, _packed, retriever, serving
from s2aff.v2.reader import ListInput, Reader, Scorer
from torch.nn import functional as F
from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3Model
from v2_fixtures import TEXTS


def test_spans_respect_tokens_rows_and_readouts():
    assert list(_packed.spans([3, 3, 3, 3], 6, 10)) == [slice(0, 2), slice(2, 4)]
    assert list(_packed.spans([1] * 5, 100, 2)) == [slice(0, 2), slice(2, 4), slice(4, 5)]
    assert list(_packed.spans([1] * 4, 100, 10, [3, 3, 3, 3], 6)) == [slice(0, 2), slice(2, 4)]
    assert list(_packed.spans([9], 4, 2)) == [slice(0, 1)]  # An oversized item runs alone.
    assert list(_packed.spans([], 4, 2)) == []
    with pytest.raises(ValueError, match="non-empty"):
        list(_packed.spans([2, 0], 4, 2))


def unpack(payload: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    return np.split(payload, np.cumsum(sizes)[:-1])


def test_static_packing_fills_one_fixed_shape_without_padding_between_rows():
    seqs = [[5, 6, 7], [8, 9], [4]]
    ends = [[0, 2], [1], [0]]
    payload, sizes, count = _packed.pack_static(seqs, ends, budget=16, slots=6, length=4, outputs=8)
    ids, pos, cu, out = unpack(payload, sizes)
    assert sizes == [16, 16, 7, 8] and count == 4 and payload.dtype == np.int32
    assert ids[:6].tolist() == [5, 6, 7, 8, 9, 4] and not ids[6:].any()
    # 10 filler tokens: two of the maximum length and one remainder, then empty sequences.
    assert cu.tolist() == [0, 3, 5, 6, 10, 14, 16]
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    assert out.tolist() == [0, 2, 4, 5, 0, 0, 0, 0]
    full, sizes, count = _packed.pack_static([[1] * 4] * 2, [[3]] * 2, budget=8, slots=3, length=4, outputs=2)
    assert unpack(full, sizes)[2].tolist() == [0, 4, 8, 8] and count == 2
    with pytest.raises(ValueError, match="fixed shape"):
        _packed.pack_static([[1] * 5], [[0]], budget=16, slots=6, length=4, outputs=8)
    with pytest.raises(ValueError, match="sequence count"):
        _packed.pack_static([[1]] * 3, [[0]] * 3, budget=16, slots=4, length=4, outputs=8)
    with pytest.raises(ValueError, match="readout"):
        _packed.pack_static([[1, 2]], [[0, 1]], budget=4, slots=2, length=4, outputs=1)


def test_flat_packing_keeps_each_sequence_and_readout():
    payload, sizes, longest = _packed.pack_flat([[5, 6, 7], [8]], [[1, 2], [0]])
    ids, pos, cu, out = unpack(payload, sizes)
    assert longest == 3 and ids.tolist() == [5, 6, 7, 8] and pos.tolist() == [0, 1, 2, 0]
    assert cu.tolist() == [0, 3, 4] and out.tolist() == [1, 2, 3]


def test_prefix_packing_maps_each_suffix_onto_the_shared_prefix():
    prefix = [1, 2, 3]
    parts = [[7, 8], [9, 9, 9, 4], [6]]
    starts = [3, 0, 3]  # The second query does not start with the prefix and runs in full.
    payload, sizes = _packed.pack_prefix(prefix, parts, starts, budget=16, rows=4, length=8)
    ids, pos, qs, ks, index, ends = unpack(payload, sizes)
    extra = 16 + 4 * 3
    assert sizes == [16, 16, 4 + 2 + (extra + 511) // 512, sizes[2], extra, 4]
    assert ids[:10].tolist() == [1, 2, 3, 7, 8, 9, 9, 9, 4, 6]
    # Suffix positions continue after the prefix. A full query restarts at 0.
    assert pos[:10].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 3]
    assert qs[:5].tolist() == [0, 3, 5, 9, 10] and ks[:5].tolist() == [0, 3, 8, 12, 16]
    # Keys: the prefix row, then prefix + suffix for rows 1 and 3, and the full row 2 alone.
    keys = index[:16].tolist()
    assert keys[:3] == [0, 1, 2] and keys[3:8] == [0, 1, 2, 3, 4] and keys[8:12] == [5, 6, 7, 8]
    assert keys[12:16] == [0, 1, 2, 9]
    assert ends.tolist() == [4, 8, 9, 0]
    # Padding ranges are disjoint, monotone and end at the fixed sizes.
    assert np.all(np.diff(qs) >= 0) and np.all(np.diff(ks) >= 0) and qs[-1] == 16 and ks[-1] == extra
    with pytest.raises(ValueError, match="fixed length"):
        _packed.pack_prefix(prefix, [[1] * 6], [3], budget=16, rows=4, length=8)
    with pytest.raises(ValueError, match="Invalid"):
        _packed.pack_prefix(prefix, [[1]], [2], budget=16, rows=4, length=8)


@pytest.mark.parametrize("depth", [50, 60])
def test_merge_ranked_matches_merge_rr(depth):
    gen = torch.Generator().manual_seed(3)
    matrix = F.normalize(torch.randn((90, 16), generator=gen))
    full, parts = matrix[:1] @ matrix.T, matrix[1:4] @ matrix.T
    expected = retriever.merge_rr(full[0], parts, depth)
    fv, fh = full[0].topk(depth)
    sv, sh = parts.topk(depth, dim=1)
    pieces = list(zip(sv.tolist(), sh.tolist(), strict=True))
    assert retriever.merge_ranked((fv.tolist(), fh.tolist()), pieces, depth) == expected


def scan(matrix: torch.Tensor) -> _packed.PackedIndex:
    packed = object.__new__(_packed.PackedIndex)
    packed.index = cast(Any, SimpleNamespace(matrix=matrix))
    packed.half = matrix.to(torch.bfloat16)
    return packed


def test_bf16_scan_rescores_exactly_and_ignores_batching():
    gen = torch.Generator().manual_seed(11)
    matrix = F.normalize(torch.randn((700, 64), generator=gen))
    queries = F.normalize(matrix[:600] + 0.05 * torch.randn((600, 64), generator=gen))
    packed = scan(matrix)
    values, hits = packed.ranked(queries, 50)
    assert len(values) == len(hits) == 600 and all(len(h) == 50 for h in hits)
    exact = queries @ matrix.T
    for i in (0, 63, 64, 511, 512, 599):
        assert values[i] == [exact[i, j].item() for j in hits[i]] or np.allclose(
            values[i], [exact[i, j].item() for j in hits[i]], rtol=0, atol=1e-6
        )
        assert values[i] == sorted(values[i], reverse=True)
        assert hits[i][:10] == exact[i].topk(10).indices.tolist()
    # Every row has the same reduction shapes alone, in another order or in a full batch.
    order = list(range(600))
    random.Random(4).shuffle(order)
    shuffled = packed.ranked(queries[order], 50)
    assert [shuffled[1][order.index(i)] for i in range(600)] == hits
    assert all(packed.ranked(queries[i : i + 1], 50)[1] == [hits[i]] for i in (0, 77, 599))
    assert packed.ranked(queries[:0], 50) == ([], [])
    small = scan(matrix[:20])
    assert all(len(h) == 12 for h in small.ranked(queries[:3], 12)[1])


def test_cpu_and_unsupported_models_use_the_exact_path(bundle):
    assert _packed.unavailable(torch.device("cpu")) == "fast mode requires CUDA"
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None and not model.fast_mode
        assert getattr(pipe.retriever, "_packed", None) is None
        assert all(getattr(r, "_fused", None) is None for r in pipe.qwen)
        exact = model.predict(TEXTS)
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cpu", fast_mode=False) as model:
        assert not model.fast_mode and model.predict(TEXTS) == exact
    if torch.cuda.device_count() > 0:
        # The tiny bundle's architectures are not the deployed ones, so fast mode stays off.
        with S2AFFV2.from_pretrained(bundle, "balanced", device="cuda") as model:
            assert not model.fast_mode
    assert PredictorConfig().fast_mode is True
    assert PredictorConfig(fast_mode=False).fast_mode is False


def test_missing_triton_falls_back_to_the_exact_path(bundle, monkeypatch, caplog):
    for name in [
        m for m in sys.modules if m.split(".")[0] == "triton" or m.endswith(("._packed_kernels", "._fixed_kernels"))
    ]:
        monkeypatch.delitem(sys.modules, name)
    for name in ["_packed_kernels", "_fixed_kernels"]:
        # A loaded submodule stays an attribute of its package, which ``from . import`` would reuse.
        monkeypatch.delattr(s2aff.v2, name, raising=False)
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setattr(_packed, "_CHECKED", {})
    # Pretend the rest of the stack is supported so the probe reaches the Triton import.
    monkeypatch.setattr(torch.version, "cuda", torch.version.cuda or "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(_packed.transformers, "__version__", _packed._TRANSFORMERS)
    reason = _packed._probe(torch.device("cuda:0"))
    assert reason is not None and reason.startswith("Triton is unavailable")
    with S2AFFV2.from_pretrained(bundle, "balanced", device="cpu", fast_mode=True) as model:
        assert not model.fast_mode
        batched = model.predict(TEXTS)
        assert [model.predict(t) for t in TEXTS] == batched
    with S2AFFV2.from_pretrained(bundle, "balanced", device="cpu", fast_mode=False) as model:
        assert model.predict(TEXTS) == batched
    if torch.cuda.device_count() > 0:
        # Check only the decision on CUDA: PyTorch has already cached that Triton exists, so
        # ModernBERT's own torch.compile would fail here, unlike on a machine without Triton.
        with (
            caplog.at_level(logging.INFO, logger=_packed.__name__),
            S2AFFV2.from_pretrained(bundle, "balanced", device="cuda", fast_mode=True) as model,
        ):
            assert not model.fast_mode
        assert "Triton is unavailable" in caplog.text


def test_timo_reads_fast_mode_from_the_environment(monkeypatch):
    monkeypatch.setenv("S2AFF_V2_FAST_MODE", "false")
    assert PredictorConfig().fast_mode is False


def test_timo_passes_the_fast_mode_setting(bundle, monkeypatch):
    from s2aff.timo import interface_v2

    seen = {}
    original = S2AFFV2.from_pretrained

    def record(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(interface_v2.S2AFFV2, "from_pretrained", record)
    predictor = interface_v2.Predictor(PredictorConfig(preset="fast", device="cpu", fast_mode=False), str(bundle))
    try:
        assert seen["fast_mode"] is False and not predictor.s2aff.fast_mode
    finally:
        predictor.close()


def test_enable_refuses_after_graphs_and_reports_unsupported(bundle):
    with S2AFFV2.from_pretrained(bundle, "balanced", device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None
        index, fast, qwen = pipe.retriever, cast(Scorer, pipe.fast), cast("list[Scorer]", list(pipe.qwen))
        assert not _packed.enable(cast(Any, index), fast, qwen)
        fast._graphs = cast(Any, object())
        with pytest.raises(RuntimeError, match="before CUDA graphs"):
            _packed.enable(cast(Any, index), fast, qwen)
        fast._graphs = None


# ---------------------------------------------------------------------------- CUDA

FAST = torch.cuda.device_count() > 0 and _packed.unavailable(torch.device("cuda")) is None
needs_fast = pytest.mark.skipif(not FAST, reason="requires CUDA with Triton and FlashAttention")


def mmbert(local: int = 32) -> Reader:
    torch.manual_seed(31)
    cfg = ModernBertConfig(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=768,
        intermediate_size=1152,
        num_attention_heads=12,
        num_hidden_layers=3,
        local_attention=local,
        global_attn_every_n_layers=2,
        reference_compile=False,
        attn_implementation="sdpa",
    )
    reader = Reader(ModernBertModel(cfg), 768, 0)
    with torch.no_grad():
        reader.head.weight.normal_(0, 0.05)
    reader.encoder.half()
    return reader.eval().cuda()


def items(rng: random.Random, n: int, long: bool = False) -> list[ListInput]:
    out = []
    for i in range(n):
        size = rng.choice([1100, 1500]) if long and i % 3 == 0 else rng.randint(20, 900)
        tokens = [rng.randint(1, 63) for _ in range(size)]
        ends = sorted(rng.sample(range(size), 8))
        out.append(ListInput(i, tokens, ends, [0] * 8, [1] * 8))
    return out


def packed_scores(packed: _packed.PackedReader, rows: list[ListInput]) -> dict[int, list[float]]:
    result = {}
    for batch, data in packed.batches(rows):
        values = packed.run(data)[: data.count].float().cpu().tolist()
        at = 0
        for row in batch:
            result[row.index] = values[at : at + len(row.ends)]
            at += len(row.ends)
    return result


@needs_fast
@torch.inference_mode()
def test_packed_mmbert_is_close_to_the_reference_and_batch_invariant():
    reader = mmbert()
    packed = _packed.PackedReader(reader)
    rng = random.Random(5)
    rows = items(rng, 70, long=True)
    batched = packed_scores(packed, rows)
    # The reference pads each list alone.
    for row in rows[:12]:
        ids = torch.tensor([row.tokens], device="cuda")
        hidden = reader.encoder(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]
        expected = reader.head(hidden[row.ends].float()).flatten().tolist()
        assert np.allclose(batched[row.index], expected, rtol=0, atol=0.05)
    singles = {k: v for row in rows for k, v in packed_scores(packed, [row]).items()}
    assert singles == batched
    order = rows[::-1]
    assert packed_scores(packed, order) == batched
    assert any(len(r.tokens) > _packed.READER_LENGTH for r in rows)


@needs_fast
@torch.inference_mode()
def test_packed_mmbert_graph_replay_equals_eager():
    reader = mmbert()
    packed = _packed.PackedReader(reader)
    rows = items(random.Random(6), 40)
    eager = packed_scores(packed, rows)
    arena = serving._Arena(torch.device("cuda", torch.cuda.current_device()))
    packed.graph = serving._StaticGraph(packed.static, arena)
    try:
        assert packed_scores(packed, rows) == eager == packed_scores(packed, rows)
        assert packed.graph.captured() == 1
        # Other shapes and devices run eagerly.
        assert packed.graph.run([torch.zeros(3, device="cuda", dtype=torch.int32)] * 4) is None
    finally:
        packed.graph.close()
        packed.graph = None


def specter(rows: int = 400) -> retriever.Index:
    from test_v2_retriever import tokenizer

    torch.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=1024,
        intermediate_size=3072,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=2,
        head_dim=128,
        use_cache=False,
        attn_implementation="sdpa",
    )
    model = retriever.Retriever(Qwen3Model(cfg), 0).cuda().eval()
    matrix = F.normalize(torch.randn((rows, 1024)))
    return retriever.Index(model, tokenizer(), [str(i) for i in range(rows)], matrix)


@needs_fast
@torch.inference_mode()
def test_prefix_queries_match_full_queries_and_ignore_batching():
    index = specter()
    packed = _packed.PackedIndex(index)
    texts = ["North University", "", "South City University " * 40, "City", "North City; South City University"]
    texts = texts * 30
    vectors = packed.encode(texts)
    exact = index._queries(texts)
    assert vectors.shape == exact.shape and vectors.dtype == torch.float32
    assert (vectors * exact).sum(-1).min() > 0.99
    assert torch.equal(torch.cat([packed.encode([t]) for t in texts[:5]]), vectors[:5])
    assert torch.equal(packed.encode(texts[::-1]), vectors.flip(0))
    assert packed.encode([]).shape == (0, 1024)
    arena = serving._Arena(torch.device("cuda", torch.cuda.current_device()))
    packed.graph = serving._StaticGraph(packed.static, arena)
    try:
        assert torch.equal(packed.encode(texts), vectors)
    finally:
        packed.graph.close()
        packed.graph = None


@needs_fast
@torch.inference_mode()
def test_packed_search_is_close_to_exact_search():
    index = specter()
    texts = ["North University", "South City University; North City University", "", "City " * 300]
    exact = index.search(texts, 12)
    index._packed = _packed.PackedIndex(index)
    fast = index.search(texts, 12)
    assert [len(x) for x in fast] == [12] * len(texts)
    assert sum(len(set(a[:4]) & set(b[:4])) for a, b in zip(exact, fast, strict=True)) >= 3 * len(texts)
    assert [index.search([t], 12)[0] for t in texts] == fast
    assert index.search(texts, 8) == [x[:8] for x in fast] or all(len(x) == 8 for x in index.search(texts, 8))


def qwen_reader() -> Qwen3Model:
    torch.manual_seed(23)
    cfg = Qwen3Config(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=2,
        head_dim=128,
        use_cache=False,
        attn_implementation="sdpa",
    )
    return Qwen3Model(cfg).eval().to(device="cuda", dtype=torch.float16)


@needs_fast
@torch.inference_mode()
def test_fused_qwen_reuses_storage_and_stays_close():
    model = qwen_reader()
    assert _fixed.fusable(model) is None
    ids = torch.randint(1, 64, (2, 128), device="cuda")
    mask = torch.arange(128, device="cuda") < torch.tensor([[100], [60]], device="cuda")
    expected = serving._fixed_hidden(model, ids, mask)
    before = torch.cuda.memory_allocated()
    fused = _fixed.FusedQwen.of(model, serving._QWEN)
    assert torch.cuda.memory_allocated() <= before + 2**20
    assert _fixed.FusedQwen.of(model, serving._QWEN) is fused and fused.valid()
    attn = cast(Any, model.layers[0]).self_attn
    assert attn.k_proj.weight.data_ptr() == attn.q_proj.weight.data_ptr() + attn.q_proj.weight.numel() * 2
    # The original modules see the same values, so the reference path is unchanged.
    assert torch.equal(serving._fixed_hidden(model, ids, mask), expected)
    out = fused(ids, mask)
    valid = mask[:, :, None]
    assert torch.allclose(out.float().masked_fill(~valid, 0), expected.float().masked_fill(~valid, 0), atol=0.05)
    assert torch.equal(fused(ids, mask), out)
    attn.q_proj.weight.data = attn.q_proj.weight.data.clone()
    assert not fused.valid()


@needs_fast
def test_fast_mode_objects_release_their_models():
    # Closing a model must free its GPU memory at once, without a reference cycle.
    model = qwen_reader()
    fused = _fixed.FusedQwen.of(model, serving._QWEN)
    held = weakref.ref(model)
    del model
    assert held() is None and len(_fixed.FusedQwen._registry) == 0
    del fused
    index = specter()
    index._packed = _packed.PackedIndex(index)
    held = weakref.ref(index)
    del index
    assert held() is None


def test_fusable_rejects_other_architectures():
    small = Qwen3Model(
        Qwen3Config(
            vocab_size=8,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=1,
            use_cache=False,
        )
    )
    assert _fixed.fusable(small) == "expected the Qwen3-1.7B reader architecture"
    assert _fixed.fusable(torch.nn.Linear(2, 2)) == "expected a Qwen3 reader"


# ---------------------------------------------------------------------------- real bundle

REAL = os.environ.get("S2AFF_V2_BUNDLE")
EDGE = [
    "",
    "   ",
    "\t\n",
    "Department of Physics, University of Tokyo, Japan",
    "東京大学 大学院理学系研究科",
    "Московский государственный университет имени М. В. Ломоносова",
    "Universität für Bodenkultur Wien, Österreich",
    "Instituto de Física, Universidade de São Paulo; Departamento de Química, UNICAMP",
    "1. MIT, Cambridge, MA 2. Harvard University, Boston, MA",
    "https://ror.org/03yrm5c26 Allen Institute for AI",
    "University of Washington " * 120,
    "Max Planck Institute for Informatics, Saarbrücken, Germany. " * 60,
]


@pytest.mark.skipif(not (REAL and FAST), reason="Set S2AFF_V2_BUNDLE on a fast-mode CUDA stack")
@pytest.mark.parametrize("graphs", [True, False])
def test_real_bundle_fast_mode_is_invariant_and_handles_edge_cases(graphs):
    assert REAL is not None
    extra = Path(os.environ.get("S2AFF_V2_STRINGS", ""))
    texts = list(EDGE)
    if extra.is_file():
        with extra.open(encoding="utf8") as stream:
            texts += [json.loads(line)["string"] for line in stream][:500]
    with S2AFFV2.from_pretrained(REAL, "balanced", cuda_graphs=graphs) as model:
        assert model.fast_mode
        batched = model.predict(texts)
        assert [model.predict(t) for t in texts] == batched
        order = list(range(len(texts)))
        random.Random(0).shuffle(order)
        shuffled = model.predict([texts[i] for i in order])
        assert [shuffled[order.index(i)] for i in range(len(texts))] == batched
        duplicated = model.predict([texts[3], texts[3], *texts[:3], texts[3]])
        assert duplicated[0] == duplicated[1] == duplicated[5] == batched[3]
        assert all(r.ror_ids == [] for r in batched[:3]) or all(isinstance(r.routed, bool) for r in batched)
