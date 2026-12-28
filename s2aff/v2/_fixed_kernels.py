"""CUDA-only elementwise kernels for the supported fixed shapes.

Loaded lazily when PyTorch ships Triton. Keep RMS reductions and attention in
PyTorch. Separate rounded multiplies from adds to match the reference encoder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor

__all__ = ["TritonError", "modern", "norm", "rotate"]

# Triton is optional on non-CUDA platforms. At runtime its JIT changes the
# function signature to accept a launch grid, constexpr values and compiler options.
if TYPE_CHECKING:
    TritonError: type[Exception]
    triton: Any = ...
    tl: Any = ...
else:
    import triton
    import triton.language as tl
    from triton.errors import TritonError


@triton.jit
def _norm(X, INV, WEIGHT, OUT, D: tl.constexpr, BLOCK: tl.constexpr, RETRIEVAL: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    keep = i < D
    x = tl.load(X + row * D + i, mask=keep, other=0.0).to(tl.float32)
    r = tl.load(INV + row)
    w = tl.load(WEIGHT + i, mask=keep, other=0.0)
    if RETRIEVAL:
        result = (x * r) * w
    else:
        result = (x * r).to(tl.float16) * w
    tl.store(OUT + row * D + i, result, mask=keep)


@triton.jit
def _qk(
    QKV,
    INV,
    C,
    S,
    WQ,
    WK,
    LENGTH,
    TOTAL_DIM: tl.constexpr,
    QK_HEADS: tl.constexpr,
    Q_GROUPS: tl.constexpr,
    RETRIEVAL: tl.constexpr,
):
    # LENGTH is a runtime width, so every fixed bucket width shares one compiled kernel.
    # One group of eight heads. Q occupies groups 0..Q_GROUPS-1, K group Q_GROUPS. Leave V intact.
    row = tl.program_id(0)
    slot = tl.program_id(1) * 8 + tl.arange(0, 8)
    i = tl.arange(0, 64)
    off = row * TOTAL_DIM + slot[:, None] * 128 + i[None, :]
    x = tl.load(QKV + off).to(tl.float32)
    y = tl.load(QKV + off + 64).to(tl.float32)
    scale = tl.load(INV + row * QK_HEADS + slot)
    if tl.program_id(1) == Q_GROUPS:
        w0 = tl.load(WK + i)
        w1 = tl.load(WK + i + 64)
    else:
        w0 = tl.load(WQ + i)
        w1 = tl.load(WQ + i + 64)
    trig = (row % LENGTH) * 128 + i
    c = tl.load(C + trig)[None, :]
    s = tl.load(S + trig)[None, :]
    # Qwen3 casts back to the projection dtype *before* multiplying by the norm weights.
    if RETRIEVAL:
        u = (x * scale[:, None]).to(tl.bfloat16).to(tl.float32) * w0[None, :]
        v = (y * scale[:, None]).to(tl.bfloat16).to(tl.float32) * w1[None, :]
    else:
        u = (x * scale[:, None]).to(tl.float16) * w0[None, :]
        v = (y * scale[:, None]).to(tl.float16) * w1[None, :]
    tl.store(QKV + off, u * c - v * s)
    tl.store(QKV + off + 64, v * c + u * s)


@triton.jit
def _modern(QKV, C, S, N: tl.constexpr, LENGTH: tl.constexpr, BLOCK: tl.constexpr):
    # Each of 24 Q/K heads has two 32-element halves.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = i < N * 768
    row = i // 768
    col = i % 768
    left = row * 2304 + (col // 32) * 64 + col % 32
    trig = (row % LENGTH) * 64 + col % 32
    c = tl.load(C + trig, mask=keep, other=0.0)
    s = tl.load(S + trig, mask=keep, other=0.0)
    x = tl.load(QKV + left, mask=keep, other=0.0)
    y = tl.load(QKV + left + 32, mask=keep, other=0.0)
    tl.store(QKV + left, x * c - y * s, mask=keep)
    tl.store(QKV + left + 32, y * c + x * s, mask=keep)


def norm(x: Tensor, inv: Tensor, weight: Tensor, out: Tensor, retrieval: bool) -> None:
    width = x.shape[-1]
    block = triton.next_power_of_2(width)
    warps = 8 if block >= 4096 else 4
    _norm[(x.numel() // width,)](x, inv, weight, out, width, block, retrieval, num_warps=warps, enable_fp_fusion=False)


def rotate(qkv: Tensor, inv: Tensor, cos: Tensor, sin: Tensor, q: Tensor, k: Tensor, retrieval: bool) -> None:
    batch, width, total_heads, head_dim = qkv.shape
    qk_heads = inv.shape[2]
    q_heads = 2 * qk_heads - total_heads
    q_groups = q_heads // 8
    _qk[(batch * width, q_groups + 1)](
        qkv,
        inv,
        cos,
        sin,
        q,
        k,
        width,
        total_heads * head_dim,
        qk_heads,
        q_groups,
        retrieval,
        num_warps=8,
        enable_fp_fusion=False,
    )


def modern(qkv: Tensor, cos: Tensor, sin: Tensor) -> None:
    batch, width = qkv.shape[:2]
    count = batch * width
    _modern[(triton.cdiv(count * 768, 512),)](qkv, cos, sin, count, width, 512, num_warps=4, enable_fp_fusion=False)
