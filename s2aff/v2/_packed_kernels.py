"""Triton epilogues for the packed fast-mode encoders.

Loaded lazily, only when fast mode is enabled on a CUDA device with Triton. Every
kernel works on flat, packed token rows: one row per token, no padding between
sequences. Unlike ``_fixed_kernels`` these kernels do not reproduce the reference
rounding order, so fast mode is close to, but not bit-identical with, v2.0.1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor, bfloat16, empty, empty_like, float8_e4m3fn, float16, float32, int32, zeros

__all__ = [
    "fp8_mm",
    "gather_kv",
    "glu",
    "modern_rope",
    "quant_fp8",
    "qwen_rope",
    "qwen_rope_packed",
    "rms",
    "rms_fp8",
    "rms_fp16",
    "rms_head",
    "silu_mul_fp8",
    "silu_mul_fp16",
]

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


# ---------------------------------------------------------------------------
# Generalized packed Qwen3 reader kernels (1.7B & 4B, FP16 & native SM89+ FP8)
# ---------------------------------------------------------------------------


@triton.jit
def _rms_fp16_kernel(X, W, O, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    keep = i < D
    x = tl.load(X + row * D + i, mask=keep, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + EPS)
    w = tl.load(W + i, mask=keep, other=0.0)
    tl.store(O + row * D + i, (x * r).to(tl.float16) * w, mask=keep)


@triton.jit
def _rms_fp8_kernel(X, W, O_FP8, SCALE, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    keep = i < D
    x = tl.load(X + row * D + i, mask=keep, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + EPS)
    w = tl.load(W + i, mask=keep, other=0.0).to(tl.float32)
    y = (x * r).to(tl.bfloat16).to(tl.float32) * w
    amax = tl.max(tl.abs(tl.where(keep, y, 0.0)), axis=0)
    sc = tl.maximum(amax / 448.0, 1e-12)
    tl.store(SCALE + row, sc)
    tl.store(O_FP8 + row * D + i, tl.clamp(y / sc, -448.0, 448.0).to(tl.float8e4nv), mask=keep)


@triton.jit
def _qwen_rope_packed_kernel(
    QKV, C, S, WQ, WK, TOTAL_DIM: tl.constexpr, Q_GROUPS: tl.constexpr, EPS: tl.constexpr, IS_BF16: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1) * 8 + tl.arange(0, 8)
    i = tl.arange(0, 64)
    off = row * TOTAL_DIM + slot[:, None] * 128 + i[None, :]
    x = tl.load(QKV + off).to(tl.float32)
    y = tl.load(QKV + off + 64).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x + y * y, axis=1) * (1.0 / 128.0) + EPS)
    if tl.program_id(1) == Q_GROUPS:
        w0, w1 = tl.load(WK + i), tl.load(WK + i + 64)
    else:
        w0, w1 = tl.load(WQ + i), tl.load(WQ + i + 64)
    if IS_BF16:
        a = (x * r[:, None]).to(tl.bfloat16).to(tl.float32) * w0.to(tl.float32)[None, :]
        b = (y * r[:, None]).to(tl.bfloat16).to(tl.float32) * w1.to(tl.float32)[None, :]
        c = tl.load(C + row * 128 + i).to(tl.float32)[None, :]
        s = tl.load(S + row * 128 + i).to(tl.float32)[None, :]
        tl.store(QKV + off, (a * c - b * s).to(tl.bfloat16))
        tl.store(QKV + off + 64, (b * c + a * s).to(tl.bfloat16))
    else:
        a = (x * r[:, None]).to(tl.float16) * w0[None, :]
        b = (y * r[:, None]).to(tl.float16) * w1[None, :]
        c = tl.load(C + row * 128 + i)[None, :]
        s = tl.load(S + row * 128 + i)[None, :]
        tl.store(QKV + off, a * c - b * s)
        tl.store(QKV + off + 64, b * c + a * s)


@triton.jit
def _silu_mul_fp16_kernel(P, O, N, H: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < tl.cast(N, tl.int64) * H
    j = (i // H) * 2 * H + i % H
    a = tl.load(P + j, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(P + j + H, mask=valid, other=0.0)
    tl.store(O + i, (a * tl.sigmoid(a)).to(tl.float16) * b, mask=valid)


@triton.jit
def _silu_mul_amax_kernel(P, O_BF16, AMAX_I32, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col_off = tl.program_id(1) * BLOCK
    idx = col_off + tl.arange(0, BLOCK)
    keep = idx < H
    base = row * (2 * H)
    a = tl.load(P + base + idx, mask=keep, other=0.0).to(tl.float32)
    b = tl.load(P + base + H + idx, mask=keep, other=0.0).to(tl.float32)
    v = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32) * b
    tl.store(O_BF16 + row * H + idx, v.to(tl.bfloat16), mask=keep)
    # Non-negative IEEE-754 float32 bit patterns preserve exact ordering under signed int32 atomic_max.
    tile_amax = tl.max(tl.abs(tl.where(keep, v, 0.0)), axis=0)
    tl.atomic_max(AMAX_I32 + row, tile_amax.to(tl.int32, bitcast=True))


@triton.jit
def _quant_from_amax_kernel(X, AMAX_I32, O_FP8, SCALE, N, H: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < tl.cast(N, tl.int64) * H
    row = i // H
    col = i % H
    amax = tl.load(AMAX_I32 + row, mask=valid, other=0).to(tl.float32, bitcast=True)
    sc = tl.maximum(amax / 448.0, 1e-12)
    tl.store(SCALE + row, sc, mask=valid & (col == 0))
    x = tl.load(X + i, mask=valid, other=0.0).to(tl.float32)
    tl.store(O_FP8 + i, tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv), mask=valid)


@triton.jit
def _quant_fp8_kernel(X, O_FP8, SCALE, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    keep = i < D
    x = tl.load(X + row * D + i, mask=keep, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(tl.where(keep, x, 0.0)), axis=0)
    sc = tl.maximum(amax / 448.0, 1e-12)
    tl.store(SCALE + row, sc)
    tl.store(O_FP8 + row * D + i, tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv), mask=keep)


def rms_fp16(hidden: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """RMS-normalize fp16 packed rows of any supported Qwen3 width."""
    n, d = hidden.shape
    if not hidden.is_contiguous() or hidden.dtype != float16:
        raise ValueError("Expected contiguous fp16 rows")
    out = empty_like(hidden)
    blk = triton.next_power_of_2(d)
    _rms_fp16_kernel[(n,)](
        hidden, weight, out, d, blk, epsilon, num_warps=8 if blk >= 4096 else 4, enable_fp_fusion=False
    )
    return out


def rms_fp8(hidden: Tensor, weight: Tensor, epsilon: float) -> tuple[Tensor, Tensor]:
    """Fused RMSNorm + dynamic per-row FP8 E4M3 quantization for packed Qwen3 rows."""
    n, d = hidden.shape
    if not hidden.is_contiguous():
        raise ValueError("Expected contiguous rows for rms_fp8")
    o_fp8 = empty((n, d), device=hidden.device, dtype=float8_e4m3fn)
    sc = empty((n, 1), device=hidden.device, dtype=float32)
    blk = triton.next_power_of_2(d)
    _rms_fp8_kernel[(n,)](
        hidden, weight, o_fp8, sc, d, blk, epsilon, num_warps=8 if blk >= 4096 else 4, enable_fp_fusion=False
    )
    return o_fp8, sc


def qwen_rope_packed(
    qkv: Tensor, cos: Tensor, sin: Tensor, q_weight: Tensor, k_weight: Tensor, epsilon: float, q_heads: int
) -> None:
    """In-place per-head Q/K RMSNorm + RoPE for packed Qwen3 ``[tokens, total_heads, 128]`` (fp16 or bf16)."""
    n, total_heads, _ = qkv.shape
    if not (qkv.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
        raise ValueError("Expected contiguous packed Qwen3 rotary inputs")
    q_groups = q_heads // 8
    _qwen_rope_packed_kernel[(n, q_groups + 1)](
        qkv,
        cos,
        sin,
        q_weight,
        k_weight,
        total_heads * 128,
        q_groups,
        epsilon,
        qkv.dtype == bfloat16,
        num_warps=8,
        enable_fp_fusion=False,
    )


def silu_mul_fp16(pair: Tensor) -> Tensor:
    """Fused ``silu(gate) * up`` in fp16 for packed Qwen3 rows."""
    n, width = pair.shape
    h = width // 2
    if not pair.is_contiguous() or width % 2:
        raise ValueError("Expected contiguous gate/up pairs")
    out = pair.new_empty((n, h))
    _silu_mul_fp16_kernel[(triton.cdiv(n * h, 512),)](pair, out, n, h, 512, num_warps=4)
    return out


def silu_mul_fp8(pair: Tensor) -> tuple[Tensor, Tensor]:
    """Two-kernel flat fused ``silu(gate) * up`` + per-row dynamic FP8 E4M3 quantization (zero fp32 scratch)."""
    n, width = pair.shape
    h = width // 2
    if not pair.is_contiguous() or width % 2:
        raise ValueError("Expected contiguous gate/up pairs")
    act_bf16 = pair.new_empty((n, h))
    amax_i32 = zeros((n,), device=pair.device, dtype=int32)
    _silu_mul_amax_kernel[(n, triton.cdiv(h, 1024))](pair, act_bf16, amax_i32, h, 1024, num_warps=8)
    o_fp8 = empty((n, h), device=pair.device, dtype=float8_e4m3fn)
    sc = empty((n, 1), device=pair.device, dtype=float32)
    _quant_from_amax_kernel[(triton.cdiv(n * h, 512),)](act_bf16, amax_i32, o_fp8, sc, n, h, 512, num_warps=4)
    return o_fp8, sc


def quant_fp8(x: Tensor) -> tuple[Tensor, Tensor]:
    """Single-pass per-row dynamic FP8 E4M3 quantization for packed rows (width <= 4096)."""
    n, d = x.shape
    if not x.is_contiguous():
        raise ValueError("Expected contiguous rows for quant_fp8")
    o_fp8 = empty((n, d), device=x.device, dtype=float8_e4m3fn)
    sc = empty((n, 1), device=x.device, dtype=float32)
    blk = triton.next_power_of_2(d)
    _quant_fp8_kernel[(n,)](x, o_fp8, sc, d, blk, num_warps=8 if blk >= 4096 else 4)
    return o_fp8, sc


@triton.jit
def _fp8_gemm_kernel(
    A,
    B,
    C,
    SA,
    SB,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    ADD_C: tl.constexpr,
):
    # Data-parallel SM89+ FP8 Tensor Core GEMM (zero Stream-K): every row accumulates K in
    # the exact same deterministic order, guaranteeing bit-for-bit row-position and M invariance.
    pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(tl.cast(M, tl.int64), BM)
    num_pid_n = N // BN
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = offs_m < M
    for _ in range(K // BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, max_num_imprecise_acc=0)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    sa = tl.load(SA + offs_m, mask=m_mask, other=0.0)[:, None]
    sb = tl.load(SB + offs_n)[None, :]
    val = acc * (sa * sb)
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if ADD_C:
        prev = tl.load(c_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        val = prev + val
    tl.store(c_ptrs, val.to(tl.bfloat16), mask=m_mask[:, None])


def fp8_mm(
    a_fp8: Tensor,
    b_fp8: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    *,
    out: Tensor | None = None,
    add_out: bool = False,
) -> Tensor:
    """Rowwise-scaled SM89+ FP8 GEMM ``(a_fp8 @ b_fp8) * scale_a * scale_b`` into bf16 (with optional fused add)."""
    m, k = a_fp8.shape
    bk_dim, n = b_fp8.shape
    if a_fp8.dtype != float8_e4m3fn or b_fp8.dtype != float8_e4m3fn:
        raise ValueError("Expected float8_e4m3fn GEMM inputs")
    if not a_fp8.is_cuda or b_fp8.device != a_fp8.device:
        raise ValueError("Expected FP8 inputs on the same CUDA device")
    for scale, size in ((scale_a, m), (scale_b, n)):
        if scale.numel() != size or scale.dtype != float32 or scale.device != a_fp8.device:
            raise ValueError("Expected one fp32 scale per row or column on the input device")
    if bk_dim != k or not k or not n or k % 64 != 0 or n % 64 != 0:
        raise ValueError(f"Expected FP8 GEMM shapes with K%64==0 and N%64==0, got ({m},{k}) @ ({bk_dim},{n})")
    if not (a_fp8.is_contiguous() and scale_a.is_contiguous() and scale_b.is_contiguous()):
        raise ValueError("Expected contiguous FP8 activations and scales")
    if out is None:
        if add_out:
            raise ValueError("add_out=True requires an output tensor")
        out = empty((m, n), device=a_fp8.device, dtype=bfloat16)
    elif out.shape != (m, n) or out.dtype != bfloat16 or out.device != a_fp8.device or not out.is_contiguous():
        raise ValueError("Expected contiguous (M, N) bf16 output on the input device")
    if m == 0:
        return out
    bm, bk = 128, 64
    bn = 256 if n % 256 == 0 else (128 if n % 128 == 0 else 64)
    grid = (triton.cdiv(m, bm) * (n // bn),)
    _fp8_gemm_kernel[grid](
        a_fp8,
        b_fp8,
        out,
        scale_a,
        scale_b,
        m,
        n,
        k,
        a_fp8.stride(0),
        a_fp8.stride(1),
        b_fp8.stride(0),
        b_fp8.stride(1),
        out.stride(0),
        out.stride(1),
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=8,
        ADD_C=add_out,
        num_warps=8 if bn >= 128 else 4,
        num_stages=3,
    )
    return out


@triton.jit
def _rms_head_kernel(
    H,
    ENDS,
    NW,
    HW,
    HB,
    OUT,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # One program per readout token: identical reduction tree for E=1 (singleton) and E=384 (batch).
    row = tl.program_id(0).to(tl.int64)
    src = tl.load(ENDS + row).to(tl.int64)
    i = tl.arange(0, BLOCK)
    keep = i < D
    x = tl.load(H + src * D + i, mask=keep, other=0.0).to(tl.float16).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + EPS)
    nw = tl.load(NW + i, mask=keep, other=0.0).to(tl.float16)
    y = ((x * r).to(tl.float16) * nw).to(tl.float32)
    hw = tl.load(HW + i, mask=keep, other=0.0).to(tl.float32)
    val = tl.sum(tl.where(keep, y * hw, 0.0), axis=0)
    if HAS_BIAS:
        val = val + tl.load(HB).to(tl.float32)
    tl.store(OUT + row, val)


def rms_head(
    hidden: Tensor,
    ends: Tensor,
    norm_weight: Tensor,
    head_weight: Tensor,
    head_bias: Tensor | None,
    epsilon: float,
) -> Tensor:
    """Fused final Qwen3 RMSNorm + fp32 linear head at ``ends`` (strictly row- and count-invariant)."""
    e = ends.numel()
    d = hidden.shape[-1]
    if not (hidden.is_contiguous() and ends.is_contiguous()):
        raise ValueError("Expected contiguous hidden states and readout indices")
    out = empty((e,), device=hidden.device, dtype=float32)
    if e == 0:
        return out
    blk = triton.next_power_of_2(d)
    hb = head_bias if head_bias is not None else out
    _rms_head_kernel[(e,)](
        hidden,
        ends,
        norm_weight,
        head_weight.view(-1),
        hb,
        out,
        d,
        blk,
        epsilon,
        head_bias is not None,
        num_warps=8 if blk >= 4096 else 4,
        enable_fp_fusion=False,
    )
    return out
