"""CUDA graph replay for fixed-shape, immutable v2 serving encoders."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

import torch
import transformers
from torch import Tensor, nn

from . import _fixed

if TYPE_CHECKING:
    from transformers import ModernBertModel, Qwen3Model

    from .reader import Scorer
    from .retriever import Index

_LOG = logging.getLogger(__name__)
# PyTorch permits only one capture at a time in a process. Replays use per-model streams.
_CAPTURE = Lock()


def _supports_bf16(device: torch.device) -> bool:
    """Check native bf16 on the encoder device, even when another GPU is current."""
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)


def _shapes(step: int, limit: int, budget: int, size: int) -> frozenset[tuple[int, int]]:
    return frozenset((min(size, budget // width), width) for width in range(step, limit + 1, step))


# Only the deployed buckets are eligible. Longer reader inputs still run, without truncation.
_QUERIES = _shapes(32, 512, 2048, 64)
_MMBERT = _shapes(64, 1024, 4096, 16)
_QWEN = _shapes(64, 1024, 1024, 8)


def _modern_masks(mask: Tensor, dtype: torch.dtype, window: int) -> tuple[Tensor, Tensor]:
    """Transformers 4.57.6 ModernBERT SDPA masks, with all construction on the input device."""
    width = mask.shape[1]
    positions = torch.arange(width, device=mask.device)
    outside = (positions[:, None] - positions[None, :]).abs() > window // 2
    blocked = torch.finfo(dtype).min
    full = torch.zeros((len(mask), 1, width, width), dtype=dtype, device=mask.device)
    full.masked_fill_(~mask[:, None, None, :], blocked)
    return full, full.masked_fill(outside, blocked)


def _fixed_hidden(encoder: ModernBertModel | Qwen3Model, ids: Tensor, mask: Tensor) -> Tensor:
    """Avoid data-dependent mask selection and the CPU window copy during capture."""
    width = ids.shape[1]
    if isinstance(encoder, transformers.Qwen3Model):
        if bool(encoder.layers[0].self_attn.is_causal):
            causal = torch.ones((width, width), device=ids.device, dtype=torch.bool).tril_()
            return encoder(input_ids=ids, attention_mask=causal & mask[:, None, None, :]).last_hidden_state
        bidir = mask[:, None, None, :].expand(ids.shape[0], 1, width, width)
        return encoder(input_ids=ids, attention_mask={"full_attention": bidir}).last_hidden_state

    return _modern_hidden(encoder, ids, mask, optimized=False)


def _modern_hidden(encoder: ModernBertModel, ids: Tensor, mask: Tensor, *, optimized: bool) -> Tensor:
    width = ids.shape[1]
    # Mirror the SDPA-only branch, including its normal choice of embedding and MLP kernels.
    encoder._maybe_set_compile()
    full, local = _modern_masks(mask, encoder.dtype, encoder.config.local_attention)
    positions = torch.arange(width, device=ids.device).unsqueeze(0)
    hidden = encoder.embeddings(input_ids=ids)
    for layer in encoder.layers:
        if optimized:
            hidden = _fixed.modern_layer(layer, hidden, full, local, positions)
        else:
            hidden = layer(hidden, attention_mask=full, sliding_window_mask=local, position_ids=positions)[0]
    return encoder.final_norm(hidden)


@dataclass
class _Replay:
    ids: Tensor
    mask: Tensor
    graph: torch.cuda.CUDAGraph
    output: Tensor
    optimized: bool

    def run(self, ids: Tensor, mask: Tensor) -> Tensor:
        self.ids.copy_(ids)
        self.mask.copy_(mask)
        self.graph.replay()
        return self.output.clone()


class _Arena:
    """One replay stream, lock and graph memory pool shared by the encoders of one serving context.

    Graphs in one pool may reuse each other's intermediate memory, and a replay may
    overwrite another graph's static output. Every replay therefore runs on this one
    stream under this one lock and copies its output before the lock is released.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.lock = Lock()
        with torch.cuda.device(device):
            self.pool = torch.cuda.graph_pool_handle()


class _Arenas:
    """Arenas of one serving context: one per device, plus one per additional Qwen reader.

    Accurate's second Qwen seed replays on its own stream and memory pool, so the two
    seeds can run concurrently. All other encoders on a device share the first arena.
    """

    def __init__(self) -> None:
        self._arenas: dict[tuple[torch.device, int], _Arena] = {}
        self._readers: dict[torch.device, int] = {}

    def get(self, device: torch.device, *, reader: bool) -> _Arena:
        lane = 0
        if reader:
            lane = self._readers.get(device, 0)
            self._readers[device] = lane + 1
        key = (device, lane)
        if key not in self._arenas:
            self._arenas[key] = _Arena(device)
        return self._arenas[key]


class _EncoderGraphs:
    """One immutable encoder, device, precision and padded mask convention per cache."""

    def __init__(
        self,
        encoder: ModernBertModel | Qwen3Model,
        shapes: frozenset[tuple[int, int]],
        *,
        retrieval: bool,
        arena: _Arena | None = None,
        forward: _fixed.Forward | None = None,
    ) -> None:
        """Capture ``forward`` as given, or verify each fixed-shape encoder bucket against the original."""
        self._encoder = encoder
        self._shapes = shapes
        self._retrieval = retrieval
        weight = next(encoder.parameters())
        self._device = weight.device
        self._dtype = weight.dtype
        if arena is None:
            arena = _Arena(self._device)
        elif arena.device != self._device:
            raise ValueError("A graph arena serves one device")
        self._arena = arena
        self._stream = arena.stream
        self._lock = arena.lock
        self._cache: dict[tuple[int, int], _Replay | None] = {}
        self._closed = False
        # Fast mode supplies a forward that intentionally differs from the reference.
        self._verify = forward is None
        self._optimized = _fixed.prepare(encoder, retrieval=retrieval) if forward is None else forward

    def close(self) -> None:
        """Finish outstanding copies before releasing storage or replacing weights."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._stream.synchronize()
                self._cache.clear()
                self._optimized = None

    def captured(self) -> int:
        """Successful captures, excluding eager fallbacks."""
        with self._lock:
            return sum(entry is not None for entry in self._cache.values())

    def _capture(self, ids: Tensor, mask: Tensor) -> _Replay:
        static_ids, static_mask = ids.clone(), mask.clone()
        # A cached bf16 copy of an fp32 master can be freed after capture, leaving a dangling pointer.
        use_bf16 = self._retrieval and _supports_bf16(self._device)
        with _CAPTURE, torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):

            def reference(x: Tensor, m: Tensor) -> Tensor:
                return _fixed_hidden(self._encoder, x, m)

            # Verify every new bucket against the original encoder before capture.
            # A mismatch reverts this shape to the original graph, without widening tolerances.
            fn = self._optimized or reference
            expected = reference(static_ids, static_mask) if self._verify and self._optimized is not None else None
            try:
                if expected is not None and not torch.equal(fn(static_ids, static_mask), expected):
                    _LOG.warning("Using reference encoder for non-identical CUDA shape %s", tuple(ids.shape))
                    fn = reference
                fn(static_ids, static_mask)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, *_fixed.triton_errors()) as error:
                if fn is reference:
                    raise
                # Triton can import but fail to compile. Capture the reference for this
                # and every later shape instead of leaving the shape without a graph.
                _LOG.warning("Optimized encoder kernels failed, capturing the reference encoder (%s)", error)
                self._optimized = None
                fn = reference
                fn(static_ids, static_mask)
            del expected
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._arena.pool, stream=self._stream):
                output = fn(static_ids, static_mask)
        return _Replay(static_ids, static_mask, graph, output, fn is self._optimized)

    def replay(self, encoder: nn.Module, ids: Tensor, mask: Tensor) -> Tensor | None:
        """Return an independent hidden state or ask the caller to use eager inference."""
        shape = (ids.shape[0], ids.shape[1])
        if (
            encoder is not self._encoder
            or encoder.training
            or next(encoder.parameters()).dtype != self._dtype
            or not torch.is_inference_mode_enabled()
            or ids.device != self._device
            or shape not in self._shapes
        ):
            return None
        with self._lock, torch.cuda.device(self._device):
            if self._closed or torch.cuda.is_current_stream_capturing():
                return None
            if shape in self._cache and self._cache[shape] is None:
                return None
            # A Python lock alone does not order asynchronous copies from different CUDA streams.
            caller = torch.cuda.current_stream()
            self._stream.wait_stream(caller)
            with torch.cuda.stream(self._stream):
                if shape not in self._cache:
                    try:
                        self._cache[shape] = self._capture(ids, mask)
                    except (RuntimeError, *_fixed.triton_errors()) as error:
                        # Negative cache entries are subject to the same finite shape bound.
                        _LOG.warning("CUDA graph capture failed for %s, using eager inference (%s)", shape, error)
                        self._cache[shape] = None
                entry = self._cache[shape]
                result = entry.run(ids, mask) if entry is not None else None
            caller.wait_stream(self._stream)
            if result is not None:
                result.record_stream(caller)
            return result


class _StaticGraph:
    """One fast-mode function of fixed-shape tensors, captured on first use and replayed in an arena.

    Inputs of any other shape, dtype or device return None, and the caller runs the
    same function eagerly. Replay and eager execution use identical kernels.
    """

    def __init__(self, fn: Callable[..., Tensor], arena: _Arena) -> None:
        # ``fn`` is usually a bound method of the owner of this graph. Closing drops it to break that cycle.
        self._fn: Callable[..., Tensor] | None = fn
        self._arena = arena
        self._lock = arena.lock
        self._stream = arena.stream
        self._static: tuple[Tensor, ...] | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._output: Tensor | None = None
        self._failed = False
        self._closed = False

    def close(self) -> None:
        """Finish outstanding copies before releasing storage or replacing weights."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._stream.synchronize()
                self._graph = self._static = self._output = self._fn = None

    def captured(self) -> int:
        with self._lock:
            return int(self._graph is not None)

    def _matches(self, inputs: Sequence[Tensor]) -> bool:
        return all(t.device == self._arena.device for t in inputs) and (
            self._static is None
            or (
                len(inputs) == len(self._static)
                and all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(inputs, self._static, strict=True))
            )
        )

    def _capture(self, fn: Callable[..., Tensor], inputs: Sequence[Tensor]) -> None:
        static = tuple(t.clone() for t in inputs)
        with _CAPTURE:
            # Compile Triton and Inductor kernels, and settle lazy state, before capture.
            for _ in range(2):
                fn(*static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._arena.pool, stream=self._stream):
                output = fn(*static)
        self._static, self._graph, self._output = static, graph, output

    def run(self, inputs: Sequence[Tensor]) -> Tensor | None:
        """Return an independent output, or None to ask the caller to run eagerly."""
        if not torch.is_inference_mode_enabled():
            return None
        with self._lock, torch.cuda.device(self._arena.device):
            fn = self._fn
            if self._closed or self._failed or fn is None or torch.cuda.is_current_stream_capturing():
                return None
            # Read the captured shapes only under the lock: another thread may be capturing them.
            if not self._matches(inputs):
                return None
            caller = torch.cuda.current_stream()
            self._stream.wait_stream(caller)
            result = None
            with torch.cuda.stream(self._stream):
                if self._graph is None:
                    try:
                        self._capture(fn, inputs)
                    except (RuntimeError, *_fixed.triton_errors()) as error:
                        _LOG.warning(
                            "CUDA graph capture failed for a packed/fused CUDA path encoder, using eager inference (%s)",
                            error,
                        )
                        self._failed = True
                if self._graph is not None and self._static is not None and self._output is not None:
                    for dest, src in zip(self._static, inputs, strict=True):
                        dest.copy_(src)
                    self._graph.replay()
                    result = self._output.clone()
            caller.wait_stream(self._stream)
            if result is not None:
                result.record_stream(caller)
            return result


def _for_stage(stage: Index | Scorer, arenas: _Arenas | None = None) -> _EncoderGraphs | None:
    from .adapters import LoRALinear
    from .retriever import Index

    if not stage._fixed_shapes or transformers.__version__ != "4.57.6":
        return None
    retrieval = isinstance(stage, Index)
    encoder = stage.model.encoder if retrieval else stage.reader.encoder
    if isinstance(encoder, transformers.Qwen3Model):
        if encoder.config.use_cache or encoder.has_sliding_layers or encoder.config.rope_scaling:
            return None
        if any(
            isinstance(layer, LoRALinear) and (layer.training or layer.dropout.p != 0.0) for layer in encoder.modules()
        ):
            return None
        shapes = _QUERIES if retrieval else _QWEN
    elif isinstance(encoder, transformers.ModernBertModel) and not retrieval:
        shapes = _MMBERT
    else:
        return None
    if encoder.training or encoder.config._attn_implementation != "sdpa" or encoder.config.output_attentions:
        return None
    device = next(encoder.parameters()).device
    dtype = torch.float32 if retrieval else torch.float16
    if device.type != "cuda" or any(p.device != device or p.dtype != dtype for p in encoder.parameters()):
        return None
    arena = None
    if arenas is not None:
        arena = arenas.get(device, reader=isinstance(encoder, transformers.Qwen3Model) and not retrieval)
    forward = None if isinstance(stage, Index) else stage._fused
    return _EncoderGraphs(encoder, shapes, retrieval=retrieval, arena=arena, forward=forward)


def captured_shapes(stage: Index | Scorer) -> int:
    """Count successful captures while the serving context is active, excluding eager fallbacks."""
    packed = stage._packed
    if packed is not None:
        graph = getattr(packed, "graph", None)
        return graph.captured() if graph is not None else 0
    return stage._graphs.captured() if stage._graphs is not None else 0


@contextmanager
def cuda_graphs(*stages: Index | Scorer) -> Generator[None, None, None]:
    """Temporarily enable graph replay on the supplied serving index and scorers.

    Enter once before accepting requests and exit after draining them. Keep weights and
    device placement fixed. Loading a state dict retires that encoder's graphs until the
    next context. CPU, dynamic batches and unrecognized configurations stay eager.
    SPECTER3 and mmBERT each replay one packed shape in fast mode. PackedQwen
    (4B, native SM89+ FP8 or fixed-shape FP16) runs eagerly. FusedQwen (including
    v2.0.1's 1.7B readers) replays padded buckets without reference comparison.
    The graphs on one device share a memory pool, a replay stream and a lock, so
    replays of different stages are serialized on the GPU. Each Qwen reader after
    the first gets its own arena, so Accurate's two seeds can replay concurrently.
    """
    arenas = _Arenas()
    with ExitStack() as stack:
        for stage in stages:
            packed = stage._packed
            if stage._graphs is not None or getattr(packed, "graph", None) is not None:
                raise RuntimeError("CUDA graphs already enabled on this stage")
            if packed is not None:
                if not hasattr(packed, "static"):
                    continue
                # A fast-mode retriever or mmBERT replays one packed shape instead.
                static = _StaticGraph(packed.static, arenas.get(packed.device, reader=False))
                hook = packed.encoder.register_load_state_dict_pre_hook(lambda *args, g=static: g.close())
                stack.callback(hook.remove)
                stack.callback(static.close)
                stack.callback(setattr, packed, "graph", None)
                packed.graph = static
                continue
            graphs = _for_stage(stage, arenas)
            if graphs is not None:
                hook = graphs._encoder.register_load_state_dict_pre_hook(lambda *args, cache=graphs: cache.close())
                stack.callback(hook.remove)
                stack.callback(graphs.close)
                stack.callback(setattr, stage, "_graphs", None)
                stage._graphs = graphs
        yield
