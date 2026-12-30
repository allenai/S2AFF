"""Fast mode: packed, prefix-cached encoders and a bf16 retrieval scan for CUDA serving.

Fast mode accelerates the following stages with small numerical differences:

* SPECTER3 queries run as packed variable-length rows in one fixed 2,048-token shape.
  The instruction prefix shared by every query is computed once per shape and its keys
  and values are reused by every query in it.
* mmBERT scores packed lists in one fixed 4,096-token shape, without padding between lists.
* Retrieval scans a bf16 copy of the registry, then rescores the top 64 cards of each
  query exactly in fp32 and ranks them by that score.

SPECTER3 and mmBERT can replay CUDA graphs. Qwen3-4B runs eagerly with PackedQwen
and varlen FlashAttention-2, using native Triton FP8 on verified SM89+ devices or
fixed-shape FP16. The v2.0.1 1.7B readers retain graph-backed ``_fixed.FusedQwen``.
Each string is independent of batch size, order and neighboring inputs.
CUDA graph replay and eager execution run the same kernels with the same shapes.
"""

from __future__ import annotations

import itertools
import logging
import os
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import torch
import transformers
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from . import _fixed
    from .reader import ListInput, Reader, Scorer
    from .retriever import Index
    from .serving import _StaticGraph

_LOG = logging.getLogger(__name__)
_TRANSFORMERS = "4.57.6"

# mmBERT: up to 32 lists of at most 1,024 tokens in 4,096 packed tokens. Longer lists run alone.
READER_TOKENS, READER_ROWS, READER_LENGTH = 4096, 32, 1024
READER_SLOTS = READER_ROWS + READER_TOKENS // READER_LENGTH
READER_OUTPUTS = READER_ROWS * 8
# Qwen3 reader: packed variable-length FlashAttention-2.
# FP8 mode uses a data-parallel Triton FP8 Tensor Core GEMM (row- and M-invariant -> zero-filler
# pack_flat up to 4,096 tokens). Pure FP16 fallback uses fixed-shape pack_static (2,048 tokens)
# so cuBLAS executes identical reductions for singletons, batches and shuffles.
QWEN_TOKENS, QWEN_FP8_TOKENS, QWEN_ROWS, QWEN_LENGTH = 2048, 4096, 16, 2048
QWEN_OUTPUTS = 384
_FP8_MAX = 448.0
# SPECTER3: up to 96 queries in 2,048 packed tokens, after one shared instruction prefix.
QUERY_TOKENS, QUERY_ROWS = 2048, 96
# Rank the registry in fixed blocks of queries, then rescore candidates in fixed groups.
SCAN_ROWS, RESCORE_ROWS, CANDIDATES = 512, 64, 64
_PROBES = ["", "A", "\n", "東京", "0", "%%"]


class Unsupported(ValueError):
    """The model, device or software stack cannot use fast mode."""


@dataclass(frozen=True)
class Batch:
    """One uploaded packed batch: token IDs, positions, sequence offsets and readout rows."""

    tensors: tuple[Tensor, ...]
    maximum: int
    static: bool
    count: int


def spans(
    lengths: Sequence[int], budget: int, rows: int, outputs: Sequence[int] = (), limit: int = 0
) -> Iterator[slice]:
    """Split consecutive items into runs within a token budget and a row count.

    With ``outputs`` and ``limit``, each run also holds at most ``limit`` readouts.
    Callers give every item at most ``budget`` tokens and ``limit`` readouts.
    """
    start = used = out = 0
    for i, n in enumerate(lengths):
        if n <= 0:
            raise ValueError("Packed sequences must be non-empty")
        extra = outputs[i] if outputs else 0
        if used and (used + n > budget or i - start >= rows or (limit and out + extra > limit)):
            yield slice(start, i)
            start, used, out = i, 0, 0
        used += n
        out += extra
    if used:
        yield slice(start, len(lengths))


def pack_flat(seqs: Sequence[Sequence[int]], ends: Sequence[Sequence[int]]) -> tuple[np.ndarray, list[int], int]:
    """Concatenate sequences without padding. Returns the payload, its split sizes and the longest length."""
    lengths = [len(s) for s in seqs]
    cu = np.array([0, *itertools.accumulate(lengths)], dtype=np.int32)
    n = int(cu[-1])
    ids = np.fromiter(itertools.chain.from_iterable(seqs), np.int32, n)
    pos = np.arange(n, dtype=np.int32) - np.repeat(cu[:-1], lengths)
    out = np.fromiter((int(at) + j for at, sub in zip(cu[:-1], ends, strict=True) for j in sub), np.int32)
    return np.concatenate([ids, pos, cu, out]), [n, n, len(cu), len(out)], max(lengths)


def pack_static(
    seqs: Sequence[Sequence[int]], ends: Sequence[Sequence[int]], budget: int, slots: int, length: int, outputs: int
) -> tuple[np.ndarray, list[int], int]:
    """Fill a fixed token budget, sequence count and readout count without padding between real sequences.

    Unused tokens form filler sequences of at most ``length`` tokens, then empty ones.
    Returns the payload, its split sizes and the number of real readouts.
    """
    lengths = [len(s) for s in seqs]
    n = sum(lengths)
    if n > budget or max(lengths) > length:
        raise ValueError("Packed rows exceed the fixed shape")
    missing = budget - n
    lengths += [length] * (missing // length) + ([missing % length] if missing % length else [])
    if len(lengths) > slots:
        raise ValueError("Packed rows exceed the fixed sequence count")
    lengths += [0] * (slots - len(lengths))
    cu = np.array([0, *itertools.accumulate(lengths)], dtype=np.int32)
    ids = np.zeros(budget, dtype=np.int32)
    ids[:n] = np.fromiter(itertools.chain.from_iterable(seqs), np.int32, n)
    pos = np.arange(budget, dtype=np.int32) - np.repeat(cu[:-1], lengths)
    real = np.fromiter((int(at) + j for at, sub in zip(cu[: len(seqs)], ends, strict=True) for j in sub), np.int32)
    if len(real) > outputs:
        raise ValueError("Packed rows exceed the fixed readout count")
    out = np.zeros(outputs, dtype=np.int32)
    out[: len(real)] = real
    return np.concatenate([ids, pos, cu, out]), [budget, budget, slots + 1, outputs], len(real)


def pack_prefix(
    prefix: Sequence[int], parts: Sequence[Sequence[int]], starts: Sequence[int], budget: int, rows: int, length: int
) -> tuple[np.ndarray, list[int]]:
    """One causal row for the shared prefix, then one row per query suffix that attends to it.

    A suffix with ``start == len(prefix)`` reuses the prefix keys and values at positions
    ``0..p-1`` and continues at position ``p``. A query with ``start == 0`` runs in full.
    Padding uses disjoint query and key ranges and is never read back.
    """
    p = len(prefix)
    seq = [prefix, *parts]
    shift = [0, *starts]
    lengths = [len(r) for r in seq]
    if len(parts) > rows or any(s not in (0, p) for s in starts) or min(lengths) <= 0:
        raise ValueError("Invalid prefix packing")
    if max(a + b for a, b in zip(lengths, shift, strict=True)) > length:
        raise ValueError("Query exceeds the fixed length")
    qptr = np.array([0, *itertools.accumulate(lengths)], dtype=np.int32)
    end = int(qptr[-1])
    if end > budget:
        raise ValueError("Queries exceed the fixed token budget")
    extra = budget + rows * p
    ids = np.zeros(budget, dtype=np.int32)
    ids[:end] = np.fromiter(itertools.chain.from_iterable(seq), np.int32, end)
    pos = np.zeros(budget, dtype=np.int32)
    shifts = np.array(shift, dtype=np.int32)
    pos[:end] = np.arange(end, dtype=np.int32) - np.repeat(qptr[:-1] - shifts, lengths)
    lens = np.array(lengths, dtype=np.int32) + shifts
    kptr = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(lens, dtype=np.int32)))
    keys = int(kptr[-1])
    offset = np.arange(keys, dtype=np.int32) - np.repeat(kptr[:-1], lens)
    index = np.zeros(extra, dtype=np.int32)
    index[:keys] = np.where(offset < np.repeat(shifts, lens), offset, offset + np.repeat(qptr[:-1] - shifts, lens))
    ends = np.zeros(rows, dtype=np.int32)
    ends[: len(parts)] = qptr[2:] - 1
    size = rows + 2 + (extra + 511) // 512
    padding = np.arange(1, size - len(qptr) + 1, dtype=np.int32) * 512
    qs = np.concatenate((qptr, np.minimum(end + padding, budget)))
    ks = np.concatenate((kptr, np.minimum(keys + padding, extra)))
    return np.concatenate([ids, pos, qs, ks, index, ends]), [budget, budget, size, size, extra, rows]


def upload(payload: np.ndarray, sizes: list[int], device: torch.device) -> tuple[Tensor, ...]:
    """One host-to-device copy per batch."""
    return tuple(torch.from_numpy(payload).to(device, non_blocking=True).split(sizes))


def _varlen(
    q: Tensor, k: Tensor, v: Tensor, cu_q: Tensor, cu_k: Tensor, maximum: int, causal: bool, window: Any
) -> Tensor:
    """FlashAttention-2 over packed sequences. Each sequence attends only within itself."""
    left, right = window
    return torch.ops.aten._flash_attention_forward(
        q, k, v, cu_q, cu_k, maximum, maximum, 0.0, causal, False, window_size_left=left, window_size_right=right
    )[0]


def _rotary(module: nn.Module, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    cos, sin = module(x, position_ids=positions.long()[None, :])
    return cos[0], sin[0]


_CHECKED: dict[torch.device, str | None] = {}


def unavailable(device: torch.device) -> str | None:
    """Why fast mode cannot run on ``device``, or None if the stack supports it."""
    if device.type != "cuda" or not torch.version.cuda:
        return "the packed/fused CUDA path requires CUDA"
    count = torch.cuda.device_count()
    if count == 0:
        return "no CUDA device is visible"
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index >= count:
        return f"no CUDA device {device}"
    if device in _CHECKED:
        return _CHECKED[device]
    reason = _probe(device)
    _CHECKED[device] = reason
    return reason


@torch.inference_mode()
def _probe(device: torch.device) -> str | None:
    if torch.cuda.get_device_capability(device)[0] < 8:
        return "the packed/fused CUDA path requires an NVIDIA GPU with compute capability 8.0 or newer"
    if transformers.__version__ != _TRANSFORMERS:
        return f"the packed/fused CUDA path is verified only with Transformers {_TRANSFORMERS}"
    try:
        from . import _fixed_kernels, _packed_kernels  # noqa: F401
    except (ImportError, OSError) as error:
        return f"Triton is unavailable ({error})"
    available = getattr(torch.backends.cuda, "is_flash_attention_available", None)
    if available is None or not available():
        return "this PyTorch build has no FlashAttention"
    try:
        with torch.cuda.device(device):
            cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
            for dtype, heads, causal, window in (
                (torch.float16, 1, False, (2, 2)),
                (torch.bfloat16, 2, True, (-1, -1)),
            ):
                q = torch.ones((5, 2, 64), dtype=dtype, device=device)
                kv = torch.ones((5, 2 // heads, 64), dtype=dtype, device=device)
                out = _varlen(q, kv, kv, cu, cu, 3, causal, window)
                if out.shape != q.shape or not torch.isfinite(out).all():
                    return "FlashAttention returned an unexpected result"
    except (RuntimeError, TypeError) as error:
        return f"variable-length FlashAttention is unavailable ({error})"
    return None


def _linear(module: nn.Module) -> nn.Linear:
    if type(module) is not nn.Linear or module.bias is not None:
        raise Unsupported("Expected plain bias-free projections")
    return module


class PackedReader:
    """mmBERT listwise scores from packed rows in one fixed shape."""

    def __init__(self, reader: Reader) -> None:
        encoder: Any = reader.encoder
        cfg = encoder.config
        if (
            not isinstance(encoder, transformers.ModernBertModel)
            or (cfg.hidden_size, cfg.num_attention_heads, cfg.intermediate_size) != (768, 12, 1152)
            or cfg.hidden_activation != "gelu"
            or reader.training
        ):
            raise Unsupported("Expected the mmBERT-base reader architecture")
        if any(p.dtype != torch.float16 or not p.is_cuda for p in encoder.parameters()):
            raise Unsupported("Expected an fp16 CUDA mmBERT reader")
        for layer in encoder.layers:
            _linear(layer.mlp.Wi)
        self.reader = reader
        self.encoder: nn.Module = encoder
        self.device = reader.head.weight.device
        self.graph: _StaticGraph | None = None

    def forward(self, ids: Tensor, pos: Tensor, cu: Tensor, ends: Tensor, maximum: int) -> Tensor:
        """Head logits at the readout tokens."""
        # Triton launches on the current CUDA device, which may differ from the model's.
        with torch.cuda.device(self.device):
            return self._forward(ids, pos, cu, ends, maximum)

    def _forward(self, ids: Tensor, pos: Tensor, cu: Tensor, ends: Tensor, maximum: int) -> Tensor:
        from . import _packed_kernels as kernels

        encoder: Any = self.encoder
        # Skip ModernBERT's torch.compile embeddings: compiled kernels can vary between
        # processes, so fast mode uses no compiled code. Dropout is off in evaluation.
        embeddings = encoder.embeddings
        hidden = embeddings.norm(embeddings.tok_embeddings(ids))
        angles: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        for layer in encoder.layers:
            attn = layer.attn
            qkv = attn.Wqkv(layer.attn_norm(hidden)).view(-1, 3, 12, 64)
            window = attn.local_attention
            if window not in angles:
                angles[window] = _rotary(attn.rotary_emb, qkv, pos)
            kernels.modern_rope(qkv, *angles[window])
            q, k, v = qkv.unbind(1)
            out = _varlen(q, k, v, cu, cu, maximum, False, window)
            hidden = hidden + attn.Wo(out.reshape(-1, 768))
            hidden = hidden + layer.mlp.Wo(kernels.glu(layer.mlp.Wi(layer.mlp_norm(hidden)), gelu=True))
        selected = encoder.final_norm(hidden.index_select(0, ends))
        return self.reader.head(selected.float()).flatten()

    def static(self, *tensors: Tensor) -> Tensor:
        """The fixed-shape function captured by CUDA graphs."""
        return self.forward(*tensors, READER_LENGTH)

    def batches(self, items: Sequence[ListInput]) -> Iterator[tuple[list[ListInput], Batch]]:
        """Upload one request: long lists alone, then the rest in fixed-shape packs, in request order."""
        long = [x for x in items if len(x.tokens) > READER_LENGTH]
        short = [x for x in items if len(x.tokens) <= READER_LENGTH]
        for row in long:
            payload, sizes, maximum = pack_flat([row.tokens], [row.ends])
            yield [row], Batch(upload(payload, sizes, self.device), maximum, False, len(row.ends))
        lengths = [len(x.tokens) for x in short]
        outputs = [len(x.ends) for x in short]
        for part in spans(lengths, READER_TOKENS, READER_ROWS, outputs, READER_OUTPUTS):
            rows = list(short[part])
            payload, sizes, count = pack_static(
                [x.tokens for x in rows],
                [x.ends for x in rows],
                READER_TOKENS,
                READER_SLOTS,
                READER_LENGTH,
                READER_OUTPUTS,
            )
            yield rows, Batch(upload(payload, sizes, self.device), READER_LENGTH, True, count)

    def run(self, batch: Batch) -> Tensor:
        """Logits for one batch, replaying the fixed shape when a CUDA graph is available."""
        if batch.static and self.graph is not None:
            result = self.graph.run(batch.tensors)
            if result is not None:
                return result
        return self.forward(*batch.tensors, batch.maximum)


class PackedIndex:
    """Prefix-cached SPECTER3 queries and a bf16 registry scan with exact fp32 rescoring."""

    def __init__(self, index: Index) -> None:
        from .retriever import INSTRUCT, QUERY_LIMIT, tokenize

        encoder: Any = index.model.encoder
        cfg = encoder.config
        if (
            not isinstance(encoder, transformers.Qwen3Model)
            or (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
            != (1024, 3072, 16, 8, 128)
            or cfg.hidden_act != "silu"
            or cfg.attention_bias
            or getattr(cfg, "rope_scaling", None)
            or encoder.has_sliding_layers
            or index.matrix.shape[1] != 1024
            or not index.matrix.is_cuda
        ):
            raise Unsupported("Expected the SPECTER3-base retriever architecture")
        if any(
            layer.self_attn.q_norm.variance_epsilon != layer.self_attn.k_norm.variance_epsilon
            for layer in encoder.layers
        ):
            raise Unsupported("Expected equal Q and K norm epsilons")
        index.model.check_precision()
        # The index owns this object through ``Index._packed``. A weak reference avoids a
        # cycle, so closing a model frees its GPU memory without waiting for garbage collection.
        self.index: Index = cast("Index", weakref.proxy(index))
        self.encoder: nn.Module = encoder
        self.device = index.matrix.device
        self.length = QUERY_LIMIT
        self.graph: _StaticGraph | None = None
        # Explicit bf16 copies of the projections, as autocast would use. Masters stay fp32.
        self.weights: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for layer in encoder.layers:
            attn, mlp = layer.self_attn, layer.mlp
            parts = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            q, k, v, o, gate, up, down = (_linear(m).weight for m in parts)
            self.weights.append(
                (torch.cat([q, k, v]).bfloat16(), o.bfloat16(), torch.cat([gate, up]).bfloat16(), down.bfloat16())
            )
        # Sentence-initial tokens can absorb the space after the instruction. Keep only
        # the longest token prefix shared by fixed synthetic beginnings, and check each
        # query against it before reuse.
        probes = tokenize(index.tokenizer, _PROBES, INSTRUCT, QUERY_LIMIT)
        self.prefix = [group[0] for group in itertools.takewhile(lambda g: len(set(g)) == 1, zip(*probes))]
        if not 1 < len(self.prefix) < 64:
            raise Unsupported("Unexpected instruction prefix")
        self.half = index.matrix.to(torch.bfloat16)
        self._offloaded: list[tuple[nn.Linear, Tensor]] = []

    def offload_projections(self) -> int:
        """Move unused fp32 projection masters off GPU after bf16 packing (saves ~1.64 GiB)."""
        if self._offloaded:
            return len(self._offloaded)
        encoder: Any = self.encoder
        moved: list[tuple[nn.Linear, Tensor]] = []
        for layer in encoder.layers:
            attn, mlp = layer.self_attn, layer.mlp
            for mod in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                lin = _linear(mod)
                if lin.weight.is_cuda:
                    lin.weight.data = lin.weight.data.to("cpu")
                    moved.append((lin, lin.weight.data))
        self._offloaded = moved
        return len(moved)

    def restore_projections(self) -> None:
        """Restore offloaded fp32 projection masters back to GPU before retiring the packed path."""
        if not self._offloaded:
            return
        for lin, _ in self._offloaded:
            if lin.weight.device != self.device:
                lin.weight.data = lin.weight.data.to(self.device)
        self._offloaded = []

    def forward(self, ids: Tensor, pos: Tensor, cu_q: Tensor, cu_k: Tensor, index: Tensor, ends: Tensor) -> Tensor:
        """Normalized fp32 vectors of the last token of each suffix row."""
        # Triton launches on the current CUDA device, which may differ from the model's.
        with torch.cuda.device(self.device):
            return self._forward(ids, pos, cu_q, cu_k, index, ends)

    def _forward(self, ids: Tensor, pos: Tensor, cu_q: Tensor, cu_k: Tensor, index: Tensor, ends: Tensor) -> Tensor:
        from . import _packed_kernels as kernels

        encoder: Any = self.encoder
        hidden = encoder.embed_tokens(ids)
        cos, sin = _rotary(encoder.rotary_emb, hidden, pos)
        for layer, (qkv_weight, out, gate, down) in zip(encoder.layers, self.weights, strict=True):
            attn = layer.self_attn
            norm = layer.input_layernorm
            qkv = F.linear(kernels.rms(hidden, norm.weight, norm.variance_epsilon), qkv_weight).view(-1, 32, 128)
            kernels.qwen_rope(qkv, cos, sin, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.variance_epsilon)
            k, v = kernels.gather_kv(qkv, index).chunk(2, 1)
            h = _varlen(qkv[:, :16], k, v, cu_q, cu_k, self.length, True, (-1, -1))
            hidden = hidden + F.linear(h.reshape(-1, 2048), out)
            norm = layer.post_attention_layernorm
            pair = F.linear(kernels.rms(hidden, norm.weight, norm.variance_epsilon), gate)
            hidden = hidden + F.linear(kernels.glu(pair, gelu=False), down)
        return F.normalize(encoder.norm(hidden.index_select(0, ends)).float(), dim=-1)

    def static(self, *tensors: Tensor) -> Tensor:
        """The fixed-shape function captured by CUDA graphs."""
        return self.forward(*tensors)

    def encode(self, texts: Sequence[str]) -> Tensor:
        """Query vectors in input order."""
        from .retriever import INSTRUCT, tokenize

        self.index.model.check_precision()
        if not texts:
            return self.index.matrix.new_empty((0, self.index.matrix.shape[1]))
        seqs = tokenize(self.index.tokenizer, texts, INSTRUCT, self.length)
        p = len(self.prefix)
        starts = [p if len(s) > p and s[:p] == self.prefix else 0 for s in seqs]
        parts = [s[a:] for s, a in zip(seqs, starts, strict=True)]
        vectors = []
        for part in spans([len(x) for x in parts], QUERY_TOKENS - p, QUERY_ROWS):
            payload, sizes = pack_prefix(self.prefix, parts[part], starts[part], QUERY_TOKENS, QUERY_ROWS, self.length)
            tensors = upload(payload, sizes, self.device)
            result = self.graph.run(tensors) if self.graph is not None else None
            if result is None:
                result = self.forward(*tensors)
            vectors.append(result[: part.stop - part.start])
        return torch.cat(vectors)

    def ranked(self, vectors: Tensor, depth: int) -> tuple[list[list[float]], list[list[int]]]:
        """Each row's ``depth`` best cards by exact fp32 score among its bf16 top candidates."""
        master = self.index.matrix
        pre = min(len(master), max(CANDIDATES, depth))
        values: list[Tensor] = []
        hits: list[Tensor] = []
        for part in vectors.split(SCAN_ROWS):
            n = len(part)
            padded = F.pad(part, (0, 0, 0, SCAN_ROWS - n)) if n < SCAN_ROWS else part
            scan_q = padded.to(torch.bfloat16)
            scores = scan_q @ self.half.T if self.half.is_cuda else scan_q.float() @ self.half.float().T
            _, found = scores.topk(pre, dim=1)
            # Rescore fixed groups of rows, so every row's reduction has the same shape.
            for at in range(0, n, RESCORE_ROWS):
                rows = found[at : at + RESCORE_ROWS]
                query = padded[at : at + RESCORE_ROWS]
                exact = torch.bmm(master[rows], query.unsqueeze(-1)).squeeze(-1)
                score, order = exact.sort(dim=1, descending=True, stable=True)
                keep = min(RESCORE_ROWS, n - at)
                values.append(score[:keep, :depth])
                hits.append(rows.gather(1, order[:keep, :depth]))
        if not values:
            return [], []
        return torch.cat(values).tolist(), torch.cat(hits).tolist()


Forward = Callable[..., Tensor]


def _invalidate(index: weakref.ref[Index]) -> Callable[..., None]:
    """A load_state_dict pre-hook that retires the private bf16 projection copies of a packed retriever."""

    def hook(*args: Any) -> None:
        owner = index()
        if owner is not None and owner._packed is not None:
            _LOG.warning("Retriever weights changed, using the exact v2.0.1 path")
            if owner._packed.graph is not None:
                owner._packed.graph.close()
            owner._packed.restore_projections()
            owner._packed = None

    return hook


_FP8_CHECKED: dict[torch.device, bool] = {}


@torch.inference_mode()
def fp8_available(device: torch.device) -> bool:
    """True when ``device`` supports accurate, row- and M-invariant SM89+ Triton FP8 GEMM."""
    env = os.environ.get("S2AFF_QWEN_FP8")
    if env is not None and env.strip().lower() in ("0", "false", "no", "off"):
        return False
    if device.type != "cuda" or not torch.version.cuda:
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device in _FP8_CHECKED:
        return _FP8_CHECKED[device]
    ok = False
    try:
        if torch.cuda.get_device_capability(device) >= (8, 9):
            from . import _packed_kernels as kernels

            with torch.cuda.device(device):
                generator = torch.Generator(device=device).manual_seed(0)
                x = torch.randn((160, 64), device=device, dtype=torch.bfloat16, generator=generator)
                x[133].copy_(x[0])
                w = torch.randn((256, 64), device=device, dtype=torch.bfloat16, generator=generator) * 0.1
                ref = F.linear(x, w)
                xq, sa = kernels.quant_fp8(x)
                wqt, sbt = _quant_weight_fp8_colwise(w.float())
                out = kernels.fp8_mm(xq, wqt, sa, sbt)
                out_s = kernels.fp8_mm(xq[:32].contiguous(), wqt, sa[:32].contiguous(), sbt)
                rel = (out.float() - ref.float()).abs().mean().item() / max(ref.float().abs().mean().item(), 1e-6)
                ok = bool(
                    torch.isfinite(out).all().item()
                    and rel < 0.15
                    and torch.equal(out[0], out[133])
                    and torch.equal(out[0], out_s[0])
                )
    except Exception:  # noqa: BLE001 - fall back to pure FP16 PackedQwen on any unsupported stack
        ok = False
    _FP8_CHECKED[device] = ok
    return ok


def _merged_weight_fp32(mod: Any) -> Tensor:
    from .adapters import LoRALinear

    if isinstance(mod, LoRALinear):
        scale = 1.0 if mod._folded_scale else (mod.alpha / mod.rank)
        return mod.base.weight.float() + scale * (mod.lora_B.float() @ mod.lora_A.float())
    return mod.weight.float()


def _quant_weight_fp8_colwise(wf: Tensor) -> tuple[Tensor, Tensor]:
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / _FP8_MAX).to(torch.float32)
    wq = (wf / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    return wq.t(), scale.t().contiguous()


class PackedQwen:
    """Eager Qwen3-4B reader with varlen FlashAttention-2 and no filler in FP8 mode.

    In FP8 mode (SM89+ Ada/Hopper/Blackwell), any LoRA adapter is merged in fp32 per layer and
    quantized per-channel to ``float8_e4m3fn`` (``3.75 GiB`` per 4B reader, zero dynamic LoRA overhead).
    In FP16 mode (SM80/SM86 Ampere or ``S2AFF_QWEN_FP8=0``), shared base weights are fused in-place
    with zero duplication and run through varlen FlashAttention-2.
    """

    _base_fused: ClassVar[weakref.WeakKeyDictionary[Any, Tensor]] = weakref.WeakKeyDictionary()

    def __init__(self, reader: Reader, *, use_fp8: bool = False, budget: int | None = None) -> None:
        from . import _fixed
        from .adapters import LoRALinear

        encoder: Any = reader.encoder
        problem = _fixed.fusable(encoder)
        if problem is not None:
            raise Unsupported(problem)
        self.reader = reader
        self.encoder: nn.Module = encoder
        self.device = reader.head.weight.device
        self.use_fp8 = use_fp8
        default_budget = QWEN_FP8_TOKENS if use_fp8 else QWEN_TOKENS
        self.budget = default_budget if budget is None else budget
        self.length = min(QWEN_LENGTH, self.budget)
        self.slots = QWEN_ROWS + (self.budget + self.length - 1) // self.length

        cfg: Any = encoder.config
        self.q_heads = int(cfg.num_attention_heads)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.total_heads = self.q_heads + 2 * self.kv_heads
        self.q_dim = self.q_heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.inter_dim = int(cfg.intermediate_size)
        self.causal = bool(encoder.layers[0].self_attn.is_causal)

        self.fp8_weights: list[
            tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor]]
        ] = []
        self.fp16_weights: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        self.loras: list[
            tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None
        ] = []

        def base_lin(m: Any) -> Any:
            return m.base if isinstance(m, LoRALinear) else m

        def scaled_b_t(m: LoRALinear) -> Tensor:
            b = m.lora_B if m._folded_scale else (m.lora_B * (m.alpha / m.rank))
            return b.t().contiguous()

        def fuse_base(group: tuple[Any, ...]) -> Tensor:
            leader = group[0]
            existing = self._base_fused.get(leader)
            if existing is not None and _fixed._views(existing, group):
                return existing
            fused = torch.cat([m.weight for m in group])
            at = 0
            for m in group:
                n = m.weight.shape[0]
                m.weight.data = fused[at : at + n]
                at += n
            self._base_fused[leader] = fused
            return fused

        with torch.no_grad():
            for layer in encoder.layers:
                attn, mlp = layer.self_attn, layer.mlp
                if use_fp8:
                    w_qkv = _quant_weight_fp8_colwise(
                        torch.cat(
                            [
                                _merged_weight_fp32(attn.q_proj),
                                _merged_weight_fp32(attn.k_proj),
                                _merged_weight_fp32(attn.v_proj),
                            ]
                        )
                    )
                    w_o = _quant_weight_fp8_colwise(_merged_weight_fp32(attn.o_proj))
                    w_gu = _quant_weight_fp8_colwise(
                        torch.cat([_merged_weight_fp32(mlp.gate_proj), _merged_weight_fp32(mlp.up_proj)])
                    )
                    w_d = _quant_weight_fp8_colwise(_merged_weight_fp32(mlp.down_proj))
                    self.fp8_weights.append((w_qkv, w_o, w_gu, w_d))
                    self.loras.append(None)
                else:
                    qb, kb, vb, ob = (
                        base_lin(attn.q_proj),
                        base_lin(attn.k_proj),
                        base_lin(attn.v_proj),
                        base_lin(attn.o_proj),
                    )
                    gb, ub, db = base_lin(mlp.gate_proj), base_lin(mlp.up_proj), base_lin(mlp.down_proj)
                    qkv_w = fuse_base((qb, kb, vb))
                    gu_w = fuse_base((gb, ub))
                    self.fp16_weights.append((qkv_w, ob.weight, gu_w, db.weight))
                    if isinstance(attn.q_proj, LoRALinear):
                        aqkv = torch.cat(
                            [attn.q_proj.lora_A, attn.k_proj.lora_A, attn.v_proj.lora_A], dim=0
                        ).contiguous()
                        agu = torch.cat([mlp.gate_proj.lora_A, mlp.up_proj.lora_A], dim=0).contiguous()
                        self.loras.append(
                            (
                                aqkv,
                                scaled_b_t(attn.q_proj),
                                scaled_b_t(attn.k_proj),
                                scaled_b_t(attn.v_proj),
                                attn.o_proj.lora_A,
                                scaled_b_t(attn.o_proj),
                                agu,
                                scaled_b_t(mlp.gate_proj),
                                scaled_b_t(mlp.up_proj),
                                mlp.down_proj.lora_A,
                                scaled_b_t(mlp.down_proj),
                            )
                        )
                    else:
                        self.loras.append(None)

    def release_replaced_weights(self) -> None:
        """Drop replaced fp16 linear/LoRA CUDA storage once FP8 warm-up has succeeded."""
        if not self.use_fp8:
            return
        from .adapters import LoRALinear

        def reject_reload(*args: Any) -> None:
            raise RuntimeError("PackedQwen released FP16 weights for FP8 serving. Reload the bundle to change weights.")

        encoder: Any = self.encoder
        encoder.register_load_state_dict_pre_hook(reject_reload)
        for layer in encoder.layers:
            for mod in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                if isinstance(mod, LoRALinear):
                    if mod.lora_A.is_cuda:
                        mod.lora_A.data = torch.empty(0, dtype=torch.float16, device="cpu")
                    if mod.lora_B.is_cuda:
                        mod.lora_B.data = torch.empty(0, dtype=torch.float16, device="cpu")
                    base = mod.base
                else:
                    base = mod
                if base.weight.is_cuda:
                    base.weight.data = torch.empty(0, dtype=torch.float16, device="cpu")

    def forward(self, ids: Tensor, pos: Tensor, cu: Tensor, ends: Tensor, maximum: int) -> Tensor:
        """Head logits at the readout tokens."""
        with torch.cuda.device(self.device):
            return self._forward(ids, pos, cu, ends, maximum)

    def _forward(self, ids: Tensor, pos: Tensor, cu: Tensor, ends: Tensor, maximum: int) -> Tensor:
        from . import _packed_kernels as kernels

        enc: Any = self.encoder
        hidden = enc.embed_tokens(ids)
        if self.use_fp8:
            hidden = hidden.to(torch.bfloat16)
        cos, sin = _rotary(enc.rotary_emb, hidden, pos)
        cos, sin = cos.contiguous(), sin.contiguous()
        q_dim, kv_dim, inter = self.q_dim, self.kv_dim, self.inter_dim

        if self.use_fp8:
            for layer, (w_qkv, w_o, w_gu, w_d) in zip(enc.layers, self.fp8_weights, strict=True):
                attn = layer.self_attn
                x_q, sa = kernels.rms_fp8(hidden, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
                qkv = kernels.fp8_mm(x_q, w_qkv[0], sa, w_qkv[1]).view(-1, self.total_heads, self.head_dim)
                kernels.qwen_rope_packed(
                    qkv, cos, sin, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.variance_epsilon, self.q_heads
                )
                q, k, v = qkv.split([self.q_heads, self.kv_heads, self.kv_heads], dim=1)
                h = _varlen(q, k, v, cu, cu, maximum, self.causal, (-1, -1)).reshape(-1, q_dim)
                h_q, sa = kernels.quant_fp8(h)
                kernels.fp8_mm(h_q, w_o[0], sa, w_o[1], out=hidden, add_out=True)
                x_q, sa = kernels.rms_fp8(
                    hidden, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
                )
                gu = kernels.fp8_mm(x_q, w_gu[0], sa, w_gu[1])
                act_q, sa = kernels.silu_mul_fp8(gu)
                kernels.fp8_mm(act_q, w_d[0], sa, w_d[1], out=hidden, add_out=True)
            return kernels.rms_head(
                hidden, ends, enc.norm.weight, self.reader.head.weight, self.reader.head.bias, enc.norm.variance_epsilon
            )
        else:
            for layer, (qkv_w, o_w, gu_w, d_w), lora in zip(enc.layers, self.fp16_weights, self.loras, strict=True):
                attn = layer.self_attn
                x = kernels.rms_fp16(hidden, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
                qkv_flat = F.linear(x, qkv_w)
                if lora is not None:
                    aqkv, qbt, kbt, vbt, oa, obt, agu, gbt, ubt, da, dbt = lora
                    aq, ak, av = F.linear(x, aqkv).chunk(3, dim=-1)
                    qkv_flat[:, :q_dim].addmm_(aq, qbt)
                    qkv_flat[:, q_dim : q_dim + kv_dim].addmm_(ak, kbt)
                    qkv_flat[:, q_dim + kv_dim :].addmm_(av, vbt)
                qkv = qkv_flat.view(-1, self.total_heads, self.head_dim)
                kernels.qwen_rope_packed(
                    qkv, cos, sin, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.variance_epsilon, self.q_heads
                )
                q, k, v = qkv.split([self.q_heads, self.kv_heads, self.kv_heads], dim=1)
                h = _varlen(q, k, v, cu, cu, maximum, self.causal, (-1, -1)).reshape(-1, q_dim)
                hidden = hidden + F.linear(h, o_w)
                if lora is not None:
                    hidden.addmm_(F.linear(h, oa), obt)
                x = kernels.rms_fp16(
                    hidden, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
                )
                gu_flat = F.linear(x, gu_w)
                if lora is not None:
                    ag, au = F.linear(x, agu).chunk(2, dim=-1)
                    gu_flat[:, :inter].addmm_(ag, gbt)
                    gu_flat[:, inter:].addmm_(au, ubt)
                act = kernels.silu_mul_fp16(gu_flat)
                hidden = hidden + F.linear(act, d_w)
                if lora is not None:
                    hidden.addmm_(F.linear(act, da), dbt)
            return kernels.rms_head(
                hidden, ends, enc.norm.weight, self.reader.head.weight, self.reader.head.bias, enc.norm.variance_epsilon
            )

    def batches(self, items: Sequence[ListInput]) -> Iterator[tuple[list[ListInput], Batch]]:
        """Pack routed Qwen rows: zero-filler ``pack_flat`` in FP8 mode, fixed-shape ``pack_static`` in FP16."""
        if self.use_fp8:
            lengths = [len(x.tokens) for x in items]
            outputs = [len(x.ends) for x in items]
            for part in spans(lengths, self.budget, QWEN_ROWS, outputs, QWEN_OUTPUTS):
                rows = list(items[part])
                payload, sizes, maximum = pack_flat([x.tokens for x in rows], [x.ends for x in rows])
                yield rows, Batch(upload(payload, sizes, self.device), maximum, False, sum(len(x.ends) for x in rows))
            return
        long = [x for x in items if len(x.tokens) > self.length]
        short = [x for x in items if len(x.tokens) <= self.length]
        for row in long:
            payload, sizes, maximum = pack_flat([row.tokens], [row.ends])
            yield [row], Batch(upload(payload, sizes, self.device), maximum, False, len(row.ends))
        lengths = [len(x.tokens) for x in short]
        outputs = [len(x.ends) for x in short]
        for part in spans(lengths, self.budget, QWEN_ROWS, outputs, QWEN_OUTPUTS):
            rows = list(short[part])
            payload, sizes, count = pack_static(
                [x.tokens for x in rows],
                [x.ends for x in rows],
                self.budget,
                self.slots,
                self.length,
                QWEN_OUTPUTS,
            )
            yield rows, Batch(upload(payload, sizes, self.device), self.length, True, count)

    def run(self, batch: Batch) -> Tensor:
        """Logits for one packed Qwen batch."""
        return self.forward(*batch.tensors, batch.maximum)


@torch.inference_mode()
def _warm_up(
    packed_index: PackedIndex, packed_reader: PackedReader, qwen: Sequence[Scorer], device: torch.device
) -> tuple[list[_fixed.FusedQwen | None], list[PackedQwen | None]]:
    """Fuse/pack supported Qwen readers and compile every Triton kernel, so failures fall back before serving.

    On failure, the locals of this frame, including any fused/packed reader, die with it.
    """
    from . import _fixed, serving

    use_packed_qwen = os.environ.get("S2AFF_PACKED_QWEN", "1").strip().lower() not in ("0", "false", "no", "off")
    payload, sizes, _ = pack_static([[0, 0]], [[1]], READER_TOKENS, READER_SLOTS, READER_LENGTH, READER_OUTPUTS)
    with torch.cuda.device(device):
        packed_index.encode(["warm-up"])
        packed_reader.forward(*upload(payload, sizes, packed_reader.device), READER_LENGTH)
        fused: list[_fixed.FusedQwen | None] = []
        selected: list[Scorer | None] = []
        for reader in qwen:
            enc = reader.reader.encoder
            if _fixed.fusable(enc) is not None:
                fused.append(None)
                selected.append(None)
            elif use_packed_qwen and _is_qwen3_4b(enc):
                fused.append(None)
                selected.append(reader)
            else:
                fused.append(_fixed.FusedQwen.of(enc, serving._QWEN))
                selected.append(None)
        height, width = min(serving._QWEN, key=lambda shape: shape[0] * shape[1])
        for forward, reader in zip(fused, qwen, strict=True):
            if forward is not None:
                ids = torch.zeros((height, width), dtype=torch.long, device=reader.device)
                forward(ids, torch.ones_like(ids, dtype=torch.bool))
        torch.cuda.synchronize(device)
        if any(reader is not None for reader in selected) and fp8_available(device):
            try:
                return fused, _warm_packed(selected, use_fp8=True)
            except Exception as error:  # noqa: BLE001 - includes Triton compiler failures and CUDA OOM
                _LOG.warning("PackedQwen FP8 warm-up failed (%s), retrying in FP16", error)
            # Leave the exception frame before releasing cached blocks. Both readers
            # must retry together because Accurate can share their packed inputs.
            torch.cuda.empty_cache()
        return fused, _warm_packed(selected, use_fp8=False)


def _warm_packed(selected: Sequence[Scorer | None], *, use_fp8: bool) -> list[PackedQwen | None]:
    """Test all selected readers before releasing any shared projection weights."""
    packed = [PackedQwen(r.reader, use_fp8=use_fp8) if r is not None else None for r in selected]
    for pq in packed:
        if pq is None:
            continue
        if use_fp8:
            payload, sizes, maximum = pack_flat([[0] * 16], [[15]])
        else:
            payload, sizes, _ = pack_static([[0] * 16], [[15]], pq.budget, pq.slots, pq.length, QWEN_OUTPUTS)
            maximum = pq.length
        out = pq.forward(*upload(payload, sizes, pq.device), maximum)
        if not torch.isfinite(out).all():
            raise RuntimeError("Non-finite PackedQwen warm-up logits")
    return packed


def _retire_packed_qwen(readers: Sequence[Scorer]) -> Callable[..., None]:
    """Retire shared FP16 packs together when an encoder or its adapters change."""
    refs = [weakref.ref(r) for r in readers]

    def hook(*args: Any) -> None:
        for ref in refs:
            owner = ref()
            if owner is not None:
                owner._packed = None

    return hook


def _is_qwen3_4b(encoder: Any) -> bool:
    if not isinstance(encoder, transformers.Qwen3Model):
        return False
    cfg: Any = encoder.config
    return (
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    ) == (2560, 9728, 32, 8, 128)


def enable(index: Index, fast: Scorer, qwen: Sequence[Scorer]) -> bool:
    """Switch a CUDA serving pipeline to the packed/fused CUDA path, or leave every stage exact.

    Returns whether the packed/fused path is active. Call before ``serving.cuda_graphs``.
    It stays off, with a warning, when the device, the software stack or a model
    architecture is unsupported, when a kernel fails to compile, when memory runs out
    or when warm-up fails for any other reason. Loading new retriever weights retires
    the packed retriever, which keeps private bf16 copies of its projections.
    """
    from . import _fixed

    stages: list[Index | Scorer] = [index, fast, *qwen]
    if any(stage._graphs is not None for stage in stages):
        raise RuntimeError("Enable the packed/fused CUDA path before CUDA graphs")
    if (
        index._packed is not None
        or fast._packed is not None
        or any(q._fused is not None or getattr(q, "_packed", None) is not None for q in qwen)
    ):
        return True
    device = index.matrix.device
    reason = unavailable(device)
    devices = {device, fast.device, *(q.device for q in qwen)}
    if reason is None and len(devices) != 1:
        reason = "the packed/fused CUDA path requires every stage on one device"
    if reason is not None:
        _LOG.warning("Using the exact v2.0.1 path: %s", reason)
        return False
    packed_index: PackedIndex | None = None
    packed_reader: PackedReader | None = None
    fused: list[_fixed.FusedQwen | None] = []
    packed_qwen: list[PackedQwen | None] = []
    failure: str | None = None
    try:
        from .adapters import LoRALinear

        for reader in qwen:
            problem = _fixed.fusable(reader.reader.encoder)
            if problem is not None:
                has_lora = isinstance(reader.reader.encoder, nn.Module) and any(
                    isinstance(m, LoRALinear) for m in reader.reader.encoder.modules()
                )
                if _is_qwen3_4b(reader.reader.encoder) or has_lora:
                    _LOG.info("Using reference CUDA Qwen path alongside packed retriever/mmBERT")
                else:
                    raise Unsupported(problem)
        packed_index = PackedIndex(index)
        packed_reader = PackedReader(fast.reader)
        fused, packed_qwen = _warm_up(packed_index, packed_reader, qwen, device)
    except Unsupported as error:
        failure = str(error)
    except torch.cuda.OutOfMemoryError:
        failure = "insufficient GPU memory for the packed/fused CUDA path"
    except Exception as error:  # noqa: BLE001 - any warm-up failure must leave the exact path serving
        # For example a read-only Triton cache, a failed ptxas call or an unexpected value.
        failure = f"packed/fused CUDA kernels failed ({type(error).__name__}: {error})"
    if failure is not None:
        # Drop every partial object before returning cached blocks to the driver.
        index._packed = fast._packed = None
        for reader in qwen:
            reader._fused = None
            if hasattr(reader, "_packed"):
                reader._packed = None
        packed_index = packed_reader = None
        fused = []
        packed_qwen = []
        torch.cuda.empty_cache()
        _LOG.warning("Using the exact v2.0.1 path: %s", failure)
        return False
    assert packed_index is not None and packed_reader is not None
    # Release unused fp32 retriever projections (~1.64 GiB) now that bf16 packed warm-up succeeded.
    packed_index.offload_projections()
    retire = _retire_packed_qwen([r for r, pq in zip(qwen, packed_qwen, strict=True) if pq is not None])
    for pq in packed_qwen:
        if pq is not None:
            if pq.use_fp8:
                pq.release_replaced_weights()
            else:
                pq.encoder.register_load_state_dict_pre_hook(retire)
    # Fusion/FP8 quantization frees each Qwen layer's original projection storage. Return those
    # cached blocks to the driver, or they fragment the allocator and raise peak reserved memory.
    torch.cuda.empty_cache()
    packed_index.encoder.register_load_state_dict_pre_hook(_invalidate(weakref.ref(index)))
    index._packed = packed_index
    fast._packed = packed_reader
    for reader, forward, pq in zip(qwen, fused, packed_qwen, strict=True):
        reader._fused = forward
        if pq is not None:
            reader._packed = pq
    return True
