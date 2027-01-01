"""Exact inference shortcuts: each must reproduce the unoptimized outputs bit for bit."""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import transformers
from s2aff import S2AFFV2
from s2aff.v2 import reader as reader_module
from s2aff.v2 import serving
from s2aff.v2.api import AffiliationResult
from s2aff.v2.cascade import Cascade
from s2aff.v2.reader import Scorer
from s2aff.v2.retriever import Index
from torch.nn import functional as F
from v2_fixtures import TEXTS, VERSION


def stages(model: S2AFFV2) -> tuple[Cascade, Scorer, list[Scorer]]:
    """The live pipeline with its concrete reader types."""
    pipe = model._pipeline
    assert pipe is not None
    return pipe, cast(Scorer, pipe.fast), cast("list[Scorer]", list(pipe.qwen))


class Lookup:
    def search(self, texts, k, *, rr):
        return [[f"ror-{i}" for i in range(k)] for _ in texts]


class Reader:
    def __init__(self, stage):
        self.stage = stage
        self.calls, self.cards = [], []

    def _values(self, texts):
        if self.stage == 0:
            return [[{"maybe": 0.5, "certain": 0.98}[t], *([0.01] * 7)] for t in texts]
        return [[0.7 if self.stage == 1 else 0.1, *([0.01] * 11)] for _ in texts]

    def score(self, texts, lists, cards=None):
        self.calls.extend(texts)
        self.cards.append(cards)
        return self._values(texts)


def test_scored_flags_skip_qwen_only_for_unscored_rows():
    texts = ["maybe", "maybe", "certain"]
    fast, slow = Reader(0), Reader(1)
    pipe = Cascade(Lookup(), fast, [slow], preset="balanced")
    full = pipe.predict(texts)
    slow.calls.clear()
    partial = pipe.predict(texts, scored=[False, True, True])
    assert slow.calls == ["maybe"]
    assert partial[1:] == full[1:]
    assert partial[0].routed and full[0].routed
    assert partial[0].candidates == full[0].candidates[:8]
    with pytest.raises(ValueError, match="scored flag"):
        pipe.predict(texts, scored=[True])


def test_accurate_shares_card_bodies_for_both_readers():
    fast, q1, q2 = Reader(0), Reader(1), Reader(2)
    Cascade(Lookup(), fast, [q1, q2], preset="accurate").predict(["maybe", "certain", "maybe"])
    assert q1.calls == q2.calls == ["maybe", "maybe"]
    assert fast.cards[0] is q1.cards[0] is q2.cards[0] and isinstance(fast.cards[0], dict)


def test_live_cpu_readers_reuse_card_text_with_different_readouts(bundle):
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cpu") as model:
        pipe, fast, (q1, q2) = stages(model)
        assert q1.builder.bidir and not q2.builder.bidir
        ids = pipe.retriever.search(TEXTS, 12, rr=True)
        for scorer in (q1, q2):
            assert scorer.run(scorer.prepare(TEXTS, ids)) == scorer.score(TEXTS, ids)
        cards: dict = {}
        mm = fast.score(TEXTS, [x[:8] for x in ids], cards)
        assert mm == fast.score(TEXTS, [x[:8] for x in ids])
        assert len(cards) == sum(len(set(x[:8])) for x in ids)
        assert q1.score(TEXTS, ids, cards) == q1.score(TEXTS, ids)


def test_body_token_cache_is_exact_and_bounded(bundle, monkeypatch):
    with S2AFFV2.from_pretrained(bundle, "fast", device="cpu") as model:
        builder = stages(model)[1].builder
    builder._bodies.clear()
    texts = ["North University | North", "South City", "North University | North", "City"]
    expected = [seq[: reader_module.CARD_TOKENS] for seq in builder.encode(texts)]
    assert [list(x) for x in builder.bodies(texts)] == expected
    assert len(builder._bodies) == 3
    with patch.object(builder, "encode", side_effect=AssertionError("cached bodies are re-encoded")):
        assert [list(x) for x in builder.bodies(texts[::-1])] == expected[::-1]
    monkeypatch.setattr(reader_module, "BODY_CACHE", 2)
    assert [list(x) for x in builder.bodies(["North", "South", "City"])] == [
        s[: reader_module.CARD_TOKENS] for s in builder.encode(["North", "South", "City"])
    ]
    assert len(builder._bodies) <= 2


def test_duplicates_run_once_with_independent_copies(bundle, monkeypatch):
    with S2AFFV2.from_pretrained(bundle, "balanced", device="cpu") as model:
        expected = [model.predict(t) for t in TEXTS]
        assert model._pipeline is not None
        original = model._pipeline.predict
        seen = []

        def record(texts, **kwargs):
            seen.extend(texts)
            return original(texts, **kwargs)

        monkeypatch.setattr(model._pipeline, "predict", record)
        texts = [TEXTS[1], TEXTS[0], TEXTS[1], TEXTS[2], TEXTS[1]]
        results = model.predict(texts)
        assert seen == [TEXTS[1], TEXTS[0]]
        assert results == [expected[1], expected[0], expected[1], expected[2], expected[1]]
        results[0].ror_ids.clear()
        results[0].probabilities.clear()
        assert results[2] == expected[1] and results[4] == expected[1]


@pytest.mark.parametrize("preset", ["fast", "balanced", "accurate"])
def test_shared_name_abstention_before_qwen(bundle, monkeypatch, preset):
    with S2AFFV2.from_pretrained(bundle, preset, device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None
        reference = pipe.predict(TEXTS)
        name = "north university"
        model._bundle = dataclasses.replace(model._bundle, shared_names=frozenset({name}))
        calls = []
        original = pipe.predict

        def record(texts, **kwargs):
            calls.append((list(texts), kwargs.get("scored")))
            return original(texts, **kwargs)

        monkeypatch.setattr(pipe, "predict", record)
        texts = ["North University", TEXTS[1], "North University."]
        results = model.predict(texts)
        routed = original(["North University"])[0].routed
        assert routed == (preset != "fast")
        empty = AffiliationResult([], [], preset, VERSION, routed)
        assert results[0] == results[2] == empty
        assert results[1] == model._result(reference[1], False)
        if preset == "fast":
            assert calls == [([TEXTS[1]], None)]
        else:
            # CPU runs one string per call. Abstentions still route, but skip Qwen.
            assert calls == [(["North University"], [False]), ([TEXTS[1]], None), (["North University."], [False])]


@pytest.mark.parametrize("k", [8, 12])
def test_prefix_ranking_matches_full_depth_with_ties_and_nan(k):
    gen = torch.Generator().manual_seed(7)
    index = object.__new__(Index)
    base = F.normalize(torch.randn((61, 64), generator=gen))
    # Duplicate cards give exact score ties inside, at and beyond the prefix.
    index.matrix = torch.cat([base, base[:20], base[:5]])
    index._fixed_shapes = True
    queries = F.normalize(torch.randn((70, 64), generator=gen))
    queries[3] = base[2]
    queries[40] = 0
    queries[41, 0] = float("nan")
    head = k + 2
    full_scores, full_ids = index._ranked(queries, 50)
    with patch.object(index, "_scores", wraps=index._scores) as scores:
        values, ids = index._ranked(queries, 50, head)
    assert ids == [r[:head] for r in full_ids]
    assert [list(map(repr, v)) for v in values] == [list(map(repr, r[:head])) for r in full_scores]
    assert scores.call_count > 3  # Three blocks, and at least one is replayed at the full depth.
    assert index._top(queries, 50, head) == [r[:head] for r in index._top(queries, 50)]
    distinct = object.__new__(Index)
    distinct.matrix, distinct._fixed_shapes = base, True
    reference = [r[:head] for r in distinct._top(queries[:40], 50)]
    with patch.object(distinct, "_scores", wraps=distinct._scores) as scores:
        assert distinct._top(queries[:40], 50, head) == reference
    assert scores.call_count == 2  # Two blocks without ties, so no replay.
    counts = [0, 2, 3, 12, 0, 2] * 2
    vectors = F.normalize(torch.randn((len(counts) + sum(counts), 64), generator=gen))
    vectors[1] = base[0]
    vectors[len(counts)] = base[1]
    assert index._round_robin(vectors, counts, k, 50, head) == index._round_robin(vectors, counts, k, 50)


def test_precision_checked_once_per_request_and_still_enforced():
    from test_v2_retriever import encoder, tokenizer

    index = Index(encoder(), tokenizer(), [str(i) for i in range(40)], F.normalize(torch.randn(40, 32)))
    index._fixed_shapes = True
    texts = ["North", "South " * 300, "North University City; South University City", "City " * 40]
    expected = index.search(texts)
    with patch.object(index.model, "check_precision", wraps=index.model.check_precision) as check:
        assert index.search(texts) == expected
    assert check.call_count == 1
    index.model.bfloat16()
    with pytest.raises(ValueError, match="fp32"):
        index.search(texts)


class Busy:
    """A pipeline stand-in that records how many requests overlap."""

    def __init__(self) -> None:
        self.active = self.most = self.calls = 0
        self.guard = threading.Lock()

    def predict(self, texts, scored=None):
        with self.guard:
            self.active += 1
            self.calls += 1
            self.most = max(self.most, self.active)
        time.sleep(0.02)
        with self.guard:
            self.active -= 1
        return [SimpleNamespace(answer=[], probabilities=[], routed=False) for _ in texts]


def test_predict_calls_and_close_are_serialized_across_threads(bundle):
    model = S2AFFV2.from_pretrained(bundle, "balanced", device="cpu")
    busy = Busy()
    assert model._pipeline is not None
    busy.retriever = model._pipeline.retriever
    model._pipeline = cast(Any, busy)
    texts = [f"{text} {i}" for i, text in enumerate(TEXTS * 8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [cast(AffiliationResult, r) for r in pool.map(model.predict, texts)]
    assert busy.calls == len(texts) and busy.most == 1 and all(r.ror_ids == [] for r in results)
    # close() waits for the running request, then later calls fail cleanly.
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(lambda: model.predict([texts[0]] * 3))
        deadline = time.monotonic() + 30
        while not busy.active and time.monotonic() < deadline:
            time.sleep(0.001)
        model.close()
        assert len(running.result()) == 3 and busy.calls == len(texts) + 1
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.predict("North University")


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="CUDA graph stack")
@pytest.mark.parametrize("preset", ["fast", "accurate"])
def test_concurrent_predict_on_unpacked_cuda_matches_eager(bundle, preset):
    texts = [*TEXTS, "East Institute of Technology", "West College, City; North University Hospital", "South " * 90]
    jobs = [texts[i % len(texts) :] + texts[: i % len(texts)] for i in range(12)]
    with S2AFFV2.from_pretrained(bundle, preset, device="cuda:0", cuda_graphs=False) as eager:
        expected = [eager.predict(job) for job in jobs]
    with S2AFFV2.from_pretrained(bundle, preset, device="cuda:0") as model:
        _, fast, _ = stages(model)
        assert serving.captured_shapes(fast) == 0
        start = threading.Barrier(6)

        def one(job):
            start.wait()
            return model.predict(job)

        with ThreadPoolExecutor(max_workers=6) as pool:
            got = list(pool.map(one, jobs[:6])) + list(pool.map(model.predict, jobs[6:]))
        assert got == expected and serving.captured_shapes(fast) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_static_graph_captures_once_under_concurrent_cold_calls_and_closes_safely():
    arena = serving._Arena(torch.device("cuda", torch.cuda.current_device()))
    calls = []

    def fn(x: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape)
        return torch.tanh(x) * 3 + x

    graph = serving._StaticGraph(fn, arena)
    inputs = [torch.randn((32, 64), device="cuda") for _ in range(8)]
    expected = [fn(x) for x in inputs]
    calls.clear()
    start = threading.Barrier(8)

    def worker(i: int) -> bool:
        start.wait()
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            out = [graph.run([x]) for x in inputs[i:] + inputs[:i]]
            torch.cuda.current_stream().synchronize()
        order = expected[i:] + expected[:i]
        return all(r is not None and torch.equal(r, e) for r, e in zip(out, order, strict=True))

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(worker, range(8)))
    # Two warm-up calls and one capture: no thread replayed a half-captured graph.
    assert graph.captured() == 1 and len(calls) == 3
    assert graph.run([torch.randn((16, 64), device="cuda")]) is None
    stop = threading.Event()

    def spin() -> bool:
        ok = True
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            while not stop.is_set():
                out = graph.run([inputs[0]])
                torch.cuda.current_stream().synchronize()
                ok &= out is None or torch.equal(out, expected[0])
        return ok

    with ThreadPoolExecutor(max_workers=4) as pool:
        spinning = [pool.submit(spin) for _ in range(4)]
        time.sleep(0.05)
        graph.close()
        time.sleep(0.02)
        stop.set()
        assert all(f.result() for f in spinning)
    assert graph.run([inputs[0]]) is None and graph._fn is None and graph.captured() == 0
    graph.close()


def test_closed_static_graph_drops_its_function_and_never_reads_shapes(monkeypatch):
    arena = SimpleNamespace(lock=threading.Lock(), stream=SimpleNamespace(synchronize=lambda: None), device="cuda:1")
    graph = serving._StaticGraph(lambda *x: x[0], cast(Any, arena))
    graph.close()
    assert graph._fn is None
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(graph, "_matches", lambda inputs: pytest.fail("read shapes after close"))
    with torch.inference_mode():
        assert graph.run([torch.zeros(1)]) is None
