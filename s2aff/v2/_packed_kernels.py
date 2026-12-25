"""Triton epilogues for the packed fast-mode encoders.

Loaded lazily, only when fast mode is enabled on a CUDA device with Triton. Every
kernel works on flat, packed token rows: one row per token, no padding between
sequences. Unlike ``_fixed_kernels`` these kernels do not reproduce the reference
rounding order, so fast mode is close to, but not bit-identical with, v2.0.1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor, bfloat16, empty_like, float32

__all__ = ["gather_kv", "glu", "modern_rope", "qwen_rope", "rms"]

# Triton is optional on non-CUDA platforms. At runtime its JIT changes the
# function signature to accept a launch grid, constexpr values and compiler options.
if TYPE_CHECKING:
    triton: Any = ...
    tl: Any = ...
else:
    import triton
    import triton.language as tl


@triton.jit
def _modern_rope(P, C, S, N, B: tl.constexpr):
    # N is a runtime token count, so unpadded long lists share one compiled kernel.
    # 12 heads of 64 values each for Q, then for K. Rotate both in place and leave V intact.
    i = tl.program_id(0) * B + tl.arange(0, B)
    keep = i < N * 768
    row = i // 768
    col = i % 768
    left = row * 2304 + (col // 32) * 64 + col % 32
    trig = row * 64 + col % 32
    c = tl.load(C + trig, mask=keep, other=0.0)
    s = tl.load(S + trig, mask=keep, other=0.0)
    x = tl.load(P + left, mask=keep, other=0.0)
    y = tl.load(P + left + 32, mask=keep, other=0.0)
    tl.store(P + left, x * c - y * s, mask=keep)
    tl.store(P + left + 32, y * c + x * s, mask=keep)


@triton.jit
def _qwen_rope(P, C, S, WQ, WK, EPS: tl.constexpr):
    # 16 query heads, then 8 key heads, of 128 values each. One program per 8 heads.
    row = tl.program_id(0)
    slot = tl.program_id(1) * 8 + tl.arange(0, 8)
    i = tl.arange(0, 64)
    left = row * 4096 + slot[:, None] * 128 + i[None, :]
    x = tl.load(P + left).to(tl.float32)
    y = tl.load(P + left + 64).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x + y * y, axis=1) * (1.0 / 128.0) + EPS)
    if tl.program_id(1) == 2:
        w0 = tl.load(WK + i)
        w1 = tl.load(WK + i + 64)
    else:
        w0 = tl.load(WQ + i)
        w1 = tl.load(WQ + i + 64)
    # Qwen3 rounds the normalized head to the projection dtype before the norm weight.
    a = (x * r[:, None]).to(tl.bfloat16).to(tl.float32) * w0[None, :]
    b = (y * r[:, None]).to(tl.bfloat16).to(tl.float32) * w1[None, :]
    c = tl.load(C + row * 128 + i)[None, :]
    s = tl.load(S + row * 128 + i)[None, :]
    tl.store(P + left, a * c - b * s)
    tl.store(P + left + 64, b * c + a * s)


@triton.jit
def _rms(P, W, O, EPS: tl.constexpr):
    i = tl.arange(0, 1024)
    offset = tl.program_id(0) * 1024 + i
    x = tl.load(P + offset)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 1024.0) + EPS)
    w = tl.load(W + i)
    tl.store(O + offset, x * scale * w)


@triton.jit
def _glu(P, O, N, H: tl.constexpr, B: tl.constexpr, GELU: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < N * H
    j = (i // H) * 2 * H + i % H
    a = tl.load(P + j, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(P + j + H, mask=valid, other=0.0)
    if GELU:
        value = (0.5 * a * (1 + tl.erf(a * 0.7071067811865476))).to(tl.float16)
    else:
        value = (a * tl.sigmoid(a)).to(tl.bfloat16)
    tl.store(O + i, value * b, mask=valid)


@triton.jit
def _gather(P, IDX, OUT):
    # Copy the 16 K and V heads (2,048 values) of each selected token into the KV buffer.
    row = tl.program_id(0)
    cols = tl.program_id(1) * 512 + tl.arange(0, 512)
    source = tl.load(IDX + row)
    x = tl.load(P + source * 4096 + 2048 + cols)
    tl.store(OUT + row * 2048 + cols, x)


def modern_rope(qkv: Tensor, cos: Tensor, sin: Tensor) -> None:
    """Rotate ModernBERT's packed ``[tokens, 3, 12, 64]`` Q and K in place."""
    n = qkv.shape[0]
    if not (qkv.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
        raise ValueError("Expected contiguous ModernBERT rotary inputs")
    _modern_rope[(triton.cdiv(n * 768, 512),)](qkv, cos, sin, n, 512, num_warps=4, enable_fp_fusion=False)


def qwen_rope(qkv: Tensor, cos: Tensor, sin: Tensor, q_weight: Tensor, k_weight: Tensor, epsilon: float) -> None:
    """Apply Qwen3's per-head RMS norms and rotary embedding to packed ``[tokens, 32, 128]`` QKV in place."""
    n = qkv.shape[0]
    if not (qkv.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
        raise ValueError("Expected contiguous Qwen3 rotary inputs")
    _qwen_rope[(n, 3)](qkv, cos, sin, q_weight, k_weight, epsilon, num_warps=8, enable_fp_fusion=False)


def rms(hidden: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """RMS-normalize fp32 rows of width 1,024 and return them in bf16."""
    if hidden.shape[-1] != 1024 or not hidden.is_contiguous() or hidden.dtype != float32:
        raise ValueError("Expected contiguous fp32 rows of width 1024")
    out = empty_like(hidden, dtype=bfloat16)
    _rms[(hidden.shape[0],)](hidden, weight, out, epsilon, num_warps=4, enable_fp_fusion=False)
    return out


def glu(pair: Tensor, *, gelu: bool) -> Tensor:
    """``act(first half) * second half`` per row: GELU in fp16 for ModernBERT, SiLU in bf16 for Qwen3."""
    n, width = pair.shape
    h = width // 2
    if not pair.is_contiguous() or width % 2:
        raise ValueError("Expected contiguous gate and value halves")
    out = pair.new_empty((n, h))
    _glu[(triton.cdiv(n * h, 512),)](pair, out, n, h, 512, gelu, num_warps=4)
    return out


def gather_kv(qkv: Tensor, index: Tensor) -> Tensor:
    """Gather the K and V heads of the packed Qwen3 tokens in ``index`` into ``[len(index), 16, 128]``."""
    out = qkv.new_empty((len(index), 16, 128))
    _gather[(len(index), 4)](qkv, index, out, num_warps=4)
    return out
