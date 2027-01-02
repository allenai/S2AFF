"""CUDA graph replay for fixed-shape, immutable v2 serving encoders."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from threading import Lock
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ._packed import PackedIndex, PackedReader, triton_errors

if TYPE_CHECKING:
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
                    except (RuntimeError, *triton_errors()) as error:
                        _LOG.warning(
                            "CUDA graph capture failed for a packed encoder, using eager inference (%s)",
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


def captured_shapes(stage: Index | Scorer) -> int:
    """Count successful captures while the serving context is active, excluding eager fallbacks."""
    graph = getattr(stage._packed, "graph", None)
    return graph.captured() if graph is not None else 0


@contextmanager
def cuda_graphs(*stages: Index | Scorer) -> Generator[None, None, None]:
    """Replay the single packed SPECTER3 and mmBERT shapes. Qwen and unpacked stages stay eager."""
    arenas: dict[torch.device, _Arena] = {}
    with ExitStack() as stack:
        for stage in stages:
            packed = stage._packed
            if not isinstance(packed, (PackedIndex, PackedReader)):
                continue
            if packed.graph is not None:
                raise RuntimeError("CUDA graphs already enabled on this stage")
            if packed.device not in arenas:
                arenas[packed.device] = _Arena(packed.device)
            graph = _StaticGraph(packed.static, arenas[packed.device])
            hook = packed.encoder.register_load_state_dict_pre_hook(lambda *args, g=graph: g.close())
            stack.callback(hook.remove)
            stack.callback(graph.close)
            stack.callback(setattr, packed, "graph", None)
            packed.graph = graph
        yield
