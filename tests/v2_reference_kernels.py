"""Reference mmBERT rotation and GLU kernels with compile-time lengths.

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


def modern_rope(qkv: Tensor, cos: Tensor, sin: Tensor) -> None:
    n = qkv.shape[0]
    _modern_rope[(triton.cdiv(n * 768, 512),)](qkv, cos, sin, n, 512, num_warps=4, enable_fp_fusion=False)


def glu(pair: Tensor, *, gelu: bool) -> Tensor:
    n, width = pair.shape
    h = width // 2
    out = pair.new_empty((n, h))
    _glu[(triton.cdiv(n * h, 512),)](pair, out, n, h, 512, gelu, num_warps=4)
    return out


def compiled(kernel: Any) -> int:
    """How many specializations of a Triton kernel this process has compiled, on any device."""
    return sum(len(entry[0]) for entry in kernel.device_caches.values())
