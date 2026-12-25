"""Copies of three Triton kernels as released, with ``N`` and ``LENGTH`` as compile-time constants.

The serving kernels now take these values at runtime so that one compiled kernel serves
every token count and width. Tests compare both versions bit for bit. Import only after
checking that Triton is available.
"""

from __future__ import annotations

from typing import Any

import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _modern_rope(P, C, S, N: tl.constexpr, B: tl.constexpr):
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
def _glu(P, O, N: tl.constexpr, H: tl.constexpr, B: tl.constexpr, GELU: tl.constexpr):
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
def _qk(QKV, INV, C, S, WQ, WK, LENGTH: tl.constexpr, RETRIEVAL: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1) * 8 + tl.arange(0, 8)
    i = tl.arange(0, 64)
    off = row * 4096 + slot[:, None] * 128 + i[None, :]
    x = tl.load(QKV + off).to(tl.float32)
    y = tl.load(QKV + off + 64).to(tl.float32)
    scale = tl.load(INV + row * 24 + slot)
    if tl.program_id(1) == 2:
        w0 = tl.load(WK + i)
        w1 = tl.load(WK + i + 64)
    else:
        w0 = tl.load(WQ + i)
        w1 = tl.load(WQ + i + 64)
    trig = (row % LENGTH) * 128 + i
    c = tl.load(C + trig)[None, :]
    s = tl.load(S + trig)[None, :]
    if RETRIEVAL:
        u = (x * scale[:, None]).to(tl.bfloat16).to(tl.float32) * w0[None, :]
        v = (y * scale[:, None]).to(tl.bfloat16).to(tl.float32) * w1[None, :]
    else:
        u = (x * scale[:, None]).to(tl.float16) * w0[None, :]
        v = (y * scale[:, None]).to(tl.float16) * w1[None, :]
    tl.store(QKV + off, u * c - v * s)
    tl.store(QKV + off + 64, v * c + u * s)


def modern_rope(qkv: Tensor, cos: Tensor, sin: Tensor) -> None:
    n = qkv.shape[0]
    _modern_rope[(triton.cdiv(n * 768, 512),)](qkv, cos, sin, n, 512, num_warps=4, enable_fp_fusion=False)


def glu(pair: Tensor, *, gelu: bool) -> Tensor:
    n, width = pair.shape
    h = width // 2
    out = pair.new_empty((n, h))
    _glu[(triton.cdiv(n * h, 512),)](pair, out, n, h, 512, gelu, num_warps=4)
    return out


def rotate(qkv: Tensor, inv: Tensor, cos: Tensor, sin: Tensor, q: Tensor, k: Tensor, retrieval: bool) -> None:
    batch, width = qkv.shape[:2]
    _qk[(batch * width, 3)](qkv, inv, cos, sin, q, k, width, retrieval, num_warps=8, enable_fp_fusion=False)


def compiled(kernel: Any) -> int:
    """How many specializations of a Triton kernel this process has compiled, on any device."""
    return sum(len(entry[0]) for entry in kernel.device_caches.values())
