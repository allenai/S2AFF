"""Fast mode: packing layouts, fallbacks, batch invariance and closeness to the exact path."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import subprocess
import sys
import weakref
from collections.abc import Callable, Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import s2aff.v2
import torch
from s2aff import S2AFFV2
from s2aff.v2 import _fixed, _packed, retriever, serving
from s2aff.v2.reader import ListInput, Reader, Scorer, _Tensors
from torch import Tensor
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
    assert _packed.unavailable(torch.device("cpu")) == "the packed/fused CUDA path requires CUDA"
    with S2AFFV2.from_pretrained(bundle, "accurate", device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None
        assert getattr(pipe.retriever, "_packed", None) is None
        assert getattr(pipe.fast, "_packed", None) is None
        assert all(getattr(r, "_fused", None) is None for r in pipe.qwen)
        exact = model.predict(TEXTS)
        assert [model.predict(t) for t in TEXTS] == exact
    if torch.cuda.device_count() > 0:
        # The tiny bundle's architectures are not the deployed ones, so the packed path stays off.
        with S2AFFV2.from_pretrained(bundle, "balanced", device="cuda") as model:
            pipe = model._pipeline
            assert pipe is not None
            assert getattr(pipe.retriever, "_packed", None) is None
            assert getattr(pipe.fast, "_packed", None) is None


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
    with S2AFFV2.from_pretrained(bundle, "balanced", device="cpu") as model:
        pipe = model._pipeline
        assert pipe is not None and getattr(pipe.retriever, "_packed", None) is None
        batched = model.predict(TEXTS)
        assert [model.predict(t) for t in TEXTS] == batched
    if torch.cuda.device_count() > 0:
        # Check only the decision on CUDA: PyTorch has already cached that Triton exists, so
        # ModernBERT's own torch.compile would fail here, unlike on a machine without Triton.
        with (
            caplog.at_level(logging.INFO, logger=_packed.__name__),
            S2AFFV2.from_pretrained(bundle, "balanced", device="cuda") as model,
        ):
            pipe = model._pipeline
            assert pipe is not None and getattr(pipe.retriever, "_packed", None) is None
        assert "Triton is unavailable" in caplog.text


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


def record_devices(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace ``torch.cuda.device`` with a recorder, so device guards can be checked without that device."""
    active: list[Any] = []

    @contextlib.contextmanager
    def device(target: Any) -> Generator[None]:
        active.append(target)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(torch.cuda, "device", device)
    return active


def test_packed_and_fused_forwards_run_with_their_own_cuda_device_active(monkeypatch):
    # Triton launches on the current device, so a model on cuda:1 must make cuda:1 current.
    active = record_devices(monkeypatch)
    target = torch.device("cuda", 1)
    seen: list[tuple[str, list[Any]]] = []

    def stub(name: str) -> Any:
        def forward(self: Any, *args: Any) -> Tensor:
            seen.append((name, list(active)))
            return torch.zeros(1)

        return forward

    monkeypatch.setattr(_packed.PackedReader, "_forward", stub("reader"))
    monkeypatch.setattr(_packed.PackedIndex, "_forward", stub("index"))
    monkeypatch.setattr(_fixed.FusedQwen, "_forward", stub("qwen"))
    reader = cast(Any, object.__new__(_packed.PackedReader))
    reader.device = target
    reader.forward(*[torch.zeros(1)] * 4, 7)
    index = cast(Any, object.__new__(_packed.PackedIndex))
    index.device = target
    index.forward(*[torch.zeros(1)] * 6)
    fused = cast(Any, object.__new__(_fixed.FusedQwen))
    fused.failed = False
    fused(SimpleNamespace(device=target), None)
    assert seen == [("reader", [target]), ("index", [target]), ("qwen", [target])]
    assert active == []


class TritonFailure(Exception):
    """Stands in for ``triton.errors.TritonError``, which is not a RuntimeError."""


def test_fused_qwen_turns_triton_errors_into_kernel_errors_and_retires_itself(monkeypatch):
    record_devices(monkeypatch)
    monkeypatch.setattr(_fixed, "triton_errors", lambda: (TritonFailure,))

    def fail(self: Any, ids: Any, mask: Any) -> Tensor:
        raise TritonFailure("cannot compile")

    monkeypatch.setattr(_fixed.FusedQwen, "_forward", fail)
    model = tiny_qwen()
    fused = _fixed.FusedQwen(model, frozenset())
    assert fused.valid()
    with pytest.raises(_fixed.KernelError, match="fused Qwen") as caught:
        fused(cast(Any, SimpleNamespace(device=torch.device("cuda", 1))), cast(Any, None))
    assert isinstance(caught.value.__cause__, TritonFailure) and isinstance(caught.value, RuntimeError)
    assert not fused.valid()


def tiny_qwen() -> Qwen3Model:
    cfg = Qwen3Config(
        vocab_size=8,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        use_cache=False,
        attn_implementation="sdpa",
    )
    torch.manual_seed(3)
    return Qwen3Model(cfg).eval()


def test_fused_qwen_detects_any_replaced_projection():
    model = tiny_qwen()
    fused = _fixed.FusedQwen(model, frozenset())
    assert fused.valid()
    for layer in cast(Any, model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        # Fused weights: new storage for any of them, including K, V and up, invalidates the fusion.
        for module in (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj):
            saved = module.weight.data
            module.weight.data = saved.clone()
            assert not fused.valid()
            module.weight.data = saved
            assert fused.valid()
            parameter = module.weight
            module.weight = torch.nn.Parameter(saved.clone())
            assert not fused.valid()
            module.weight = parameter
        # The output projections are used directly, so only a new parameter object matters.
        for module in (attn.o_proj, mlp.down_proj):
            parameter = module.weight
            module.weight = torch.nn.Parameter(parameter.data.clone())
            assert not fused.valid()
            module.weight = parameter
            assert fused.valid()


class Hidden:
    """A fused Qwen stand-in that returns a constant hidden state, or raises a kernel error."""

    def __init__(self, shapes: frozenset[tuple[int, int]], fail: bool = False) -> None:
        self.shapes, self.fail, self.calls = shapes, fail, 0
        self.broken = False

    def valid(self) -> bool:
        return not self.broken

    def __call__(self, ids: Tensor, mask: Tensor) -> Tensor:
        self.calls += 1
        if self.fail:
            self.broken = True
            raise _fixed.KernelError("Could not compile fused Qwen kernels")
        return torch.full((*ids.shape, 32), 0.25)


class Graphs:
    def __init__(self, hit: Tensor | None) -> None:
        self.hit, self.calls = hit, 0

    def replay(self, encoder: Any, ids: Tensor, mask: Tensor) -> Tensor | None:
        self.calls += 1
        return self.hit


def test_graph_miss_still_runs_the_fused_qwen_forward(caplog):
    reader = Reader(tiny_qwen(), 32, 0).eval()
    tokens = torch.randint(1, 8, (2, 16), generator=torch.Generator().manual_seed(1))
    attention = torch.arange(16) < torch.tensor([[16], [11]])
    inputs = _Tensors(tokens, attention, torch.tensor([3, 26]), True)
    with torch.inference_mode():
        stock = reader._run(inputs)
        fused_value = reader.head(torch.full((2, 32), 0.25)).flatten()
        # A graph miss (failed or closed capture) runs the fused forward, like eager serving.
        fused, miss = Hidden(frozenset({(2, 16)})), Graphs(None)
        assert torch.equal(reader._run(inputs, cast(Any, miss), cast(Any, fused)), fused_value)
        assert miss.calls == 1 and fused.calls == 1
        assert torch.equal(reader._run(inputs, None, cast(Any, fused)), fused_value) and fused.calls == 2
        # A graph hit skips the fused forward.
        hit = Graphs(torch.full((2, 16, 32), 0.25))
        assert torch.equal(reader._run(inputs, cast(Any, hit), cast(Any, fused)), fused_value) and fused.calls == 2
        # Other shapes use the stock encoder.
        assert torch.equal(reader._run(inputs, cast(Any, miss), cast(Any, Hidden(frozenset({(2, 32)})))), stock)
        # A kernel failure falls back to the stock encoder once, then skips the fused forward.
        failing = Hidden(frozenset({(2, 16)}), fail=True)
        with caplog.at_level(logging.WARNING, logger="s2aff.v2.reader"):
            assert torch.equal(reader._run(inputs, cast(Any, miss), cast(Any, failing)), stock)
            assert torch.equal(reader._run(inputs, cast(Any, miss), cast(Any, failing)), stock)
        assert failing.calls == 1 and "Fused Qwen kernels failed" in caplog.text


class Stage:
    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


def fake_enable(monkeypatch: pytest.MonkeyPatch, fail: str = "", error: Callable[[], Exception] | None = None) -> Any:
    """Stub the packed and fused objects so ``enable`` runs its control flow on any machine."""
    active = record_devices(monkeypatch)
    target = torch.device("cuda", 1)
    built: list[weakref.ref[Any]] = []
    released: list[list[bool]] = []

    def maybe(where: str) -> None:
        assert active == [target]
        if fail == where and error is not None:
            raise error()

    class PackedIndex:
        def __init__(self, index: Any) -> None:
            self.encoder, self.graph = torch.nn.Linear(2, 2), None
            built.append(weakref.ref(self))

        def encode(self, texts: list[str]) -> None:
            maybe("index")

        def offload_projections(self) -> None:
            pass

        def restore_projections(self) -> None:
            pass

    class PackedReader:
        device = target

        def __init__(self, reader: Any) -> None:
            built.append(weakref.ref(self))

        def forward(self, *args: Any) -> None:
            maybe("reader")

    class Fused:
        def __call__(self, ids: Tensor, mask: Tensor) -> None:
            maybe("qwen")

    def of(encoder: Any, shapes: Any) -> Fused:
        fused = Fused()
        built.append(weakref.ref(fused))
        return fused

    monkeypatch.setattr(_packed, "unavailable", lambda device: None)
    monkeypatch.setattr(_packed, "PackedIndex", PackedIndex)
    monkeypatch.setattr(_packed, "PackedReader", PackedReader)
    monkeypatch.setattr(_packed, "upload", lambda payload, sizes, device: [torch.zeros(1)] * 4)
    monkeypatch.setattr(_fixed, "fusable", lambda encoder: None)
    monkeypatch.setattr(_fixed.FusedQwen, "of", of)
    # Qwen warm-up inputs would live on the target device: build them on the CPU instead.
    zeros: Any = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: zeros(*args, **{**kwargs, "device": "cpu"}))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append([ref() is None for ref in built]))
    index = Stage(_graphs=None, _packed=None, matrix=SimpleNamespace(device=target))
    fast = Stage(_graphs=None, _packed=None, device=target, reader=object())
    qwen = [Stage(_graphs=None, _fused=None, device=target, reader=SimpleNamespace(encoder=object()))]
    return SimpleNamespace(index=index, fast=fast, qwen=qwen, built=built, released=released)


@pytest.mark.parametrize("fail", ["index", "reader", "qwen"])
@pytest.mark.parametrize(
    "error",
    [
        lambda: OSError(30, "Read-only file system: '~/.triton/cache'"),
        lambda: PermissionError(13, "Permission denied"),
        lambda: subprocess.CalledProcessError(1, ["ptxas"]),
        lambda: ValueError("unexpected value"),
        lambda: _fixed.KernelError("Could not compile fused Qwen kernels"),
    ],
)
def test_enable_falls_back_and_rolls_back_every_stage_on_any_warmup_error(monkeypatch, caplog, fail, error):
    fake = fake_enable(monkeypatch, fail, error)
    with caplog.at_level(logging.WARNING, logger=_packed.__name__):
        assert not _packed.enable(fake.index, fake.fast, fake.qwen)
    assert fake.index._packed is None and fake.fast._packed is None and fake.qwen[0]._fused is None
    # Every partial object is released before cached blocks go back to the driver.
    assert fake.built and fake.released and all(fake.released[-1])
    record = next(r for r in caplog.records if r.name == _packed.__name__)
    assert record.levelno == logging.WARNING and type(error()).__name__ in record.getMessage()
    assert record.getMessage().startswith("Using the exact v2.0.1 path: packed/fused CUDA kernels failed")


def test_enable_warns_when_unsupported_and_retires_packed_retriever_on_new_weights(monkeypatch, caplog):
    fake = fake_enable(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=_packed.__name__):
        assert _packed.enable(fake.index, fake.fast, fake.qwen)
    packed = fake.index._packed
    assert packed is not None and fake.fast._packed is not None and fake.qwen[0]._fused is not None
    assert not caplog.records
    closed: list[bool] = []
    packed.graph = SimpleNamespace(close=lambda: closed.append(True))
    with caplog.at_level(logging.WARNING, logger=_packed.__name__):
        packed.encoder.load_state_dict(packed.encoder.state_dict())
    assert fake.index._packed is None and closed == [True]
    assert "Retriever weights changed" in caplog.text
    caplog.clear()
    fake.fast._packed = fake.qwen[0]._fused = None
    # Unsupported stacks and architectures also log the reason as a warning.
    monkeypatch.setattr(_packed, "unavailable", lambda device: "no CUDA device is visible")
    with caplog.at_level(logging.WARNING, logger=_packed.__name__):
        assert not _packed.enable(fake.index, fake.fast, fake.qwen[:0])
    monkeypatch.setattr(_packed, "unavailable", lambda device: None)
    monkeypatch.setattr(_fixed, "fusable", lambda encoder: "expected a Qwen3 reader")
    with caplog.at_level(logging.WARNING, logger=_packed.__name__):
        assert not _packed.enable(fake.index, fake.fast, fake.qwen)
    messages = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert messages == [
        (logging.WARNING, "Using the exact v2.0.1 path: no CUDA device is visible"),
        (logging.WARNING, "Using the exact v2.0.1 path: expected a Qwen3 reader"),
    ]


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
    assert _fixed.fusable(small) == "expected the Qwen3-1.7B or Qwen3-4B reader architecture"
    assert _fixed.fusable(torch.nn.Linear(2, 2)) == "expected a Qwen3 reader"


@needs_fast
@torch.inference_mode()
def test_new_retriever_weights_retire_the_packed_copies():
    index = specter()
    texts = ["North University", "South City University; North City University", ""]
    exact = index.search(texts, 12)
    index._packed = _packed.PackedIndex(index)
    index._packed.encoder.register_load_state_dict_pre_hook(_packed._invalidate(weakref.ref(index)))
    assert [len(x) for x in index.search(texts, 12)] == [12] * 3
    # Loading through the parent module reaches the encoder's hook.
    with torch.no_grad():
        state = {k: v.clone() for k, v in index.model.state_dict().items()}
    index.model.load_state_dict(state)
    assert index._packed is None and index.search(texts, 12) == exact


@needs_fast
@torch.inference_mode()
def test_runtime_lengths_reproduce_compile_time_kernels_bit_for_bit():
    import v2_reference_kernels as released
    from s2aff.v2 import _fixed_kernels, _packed_kernels

    gen = torch.Generator(device="cuda").manual_seed(3)

    def randn(*shape: int, dtype: torch.dtype = torch.float16) -> Tensor:
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    rope, glu = released.compiled(_packed_kernels._modern_rope), released.compiled(_packed_kernels._glu)
    # Long mmBERT lists run unpadded, so every token count is possible, including above 1,024.
    counts = [1, 7, 64, 333, 1000, 1024, 1025, 1100, 1500, 2047, 3001, 4096, 5000, 8191]
    for n in counts:
        qkv, cos, sin = randn(n, 3, 12, 64), randn(n, 64), randn(n, 64)
        new, old = qkv.clone(), qkv.clone()
        _packed_kernels.modern_rope(new, cos, sin)
        released.modern_rope(old, cos, sin)
        assert torch.equal(new, old) and not torch.equal(new, qkv)
        for gelu, h, dtype in ((True, 1152, torch.float16), (False, 3072, torch.bfloat16)):
            pair = randn(n, 2 * h, dtype=dtype)
            assert torch.equal(_packed_kernels.glu(pair, gelu=gelu), released.glu(pair, gelu=gelu))
    # Triton still specializes integers by divisibility, but no longer by value.
    assert released.compiled(_packed_kernels._modern_rope) - rope <= 3
    assert released.compiled(_packed_kernels._glu) - glu <= 6
    qk = released.compiled(_fixed_kernels._qk)
    for retrieval, shapes, dtype in ((False, serving._QWEN, torch.float16), (True, serving._QUERIES, torch.bfloat16)):
        for height, width in sorted(shapes):
            qkv = randn(height, width, 32, 128, dtype=dtype)
            inv = torch.rand((height, width, 24, 1), device="cuda", generator=gen) + 0.5
            cos, sin = randn(1, width, 128, dtype=dtype), randn(1, width, 128, dtype=dtype)
            wq, wk = randn(128, dtype=dtype), randn(128, dtype=dtype)
            new, old = qkv.clone(), qkv.clone()
            _fixed_kernels.rotate(new, inv, cos, sin, wq, wk, retrieval)
            released.rotate(old, inv, cos, sin, wq, wk, retrieval)
            assert torch.equal(new, old) and torch.equal(new[:, :, 24:], qkv[:, :, 24:])
    # All 16 widths of each precision share one compiled kernel.
    assert released.compiled(_fixed_kernels._qk) - qk <= 2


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
        pipe = model._pipeline
        assert pipe is not None and getattr(pipe.retriever, "_packed", None) is not None
        batched = model.predict(texts)
        assert [model.predict(t) for t in texts] == batched
        order = list(range(len(texts)))
        random.Random(0).shuffle(order)
        shuffled = model.predict([texts[i] for i in order])
        assert [shuffled[order.index(i)] for i in range(len(texts))] == batched
        duplicated = model.predict([texts[3], texts[3], *texts[:3], texts[3]])
        assert duplicated[0] == duplicated[1] == duplicated[5] == batched[3]
        assert all(r.ror_ids == [] for r in batched[:3]) or all(isinstance(r.routed, bool) for r in batched)
