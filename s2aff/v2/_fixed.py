"""Fixed-shape inference for the three certified CUDA encoders.

The graph owns all derived projection weights. Model parameters and forward
methods are never replaced, so eager calls, training, and other stages remain
independent. Unsupported layouts use the regular Transformers implementation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
import transformers
from torch import Tensor
from torch.nn import functional as F

_LOG = logging.getLogger(__name__)
Forward = Callable[[Tensor, Tensor], Tensor]


def _inverse(x: Tensor, epsilon: float) -> Tensor:
    # Use the original PyTorch reduction and rsqrt, including the fp32 accumulator.
    return torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + epsilon)


class _Qwen:
    """Frozen 16-Q / 8-KV Qwen3 layers in the retriever or an fp16 reader."""

    def __init__(self, model: Any, retrieval: bool) -> None:
        self.model = model
        self.retrieval = retrieval
        self.dtype = torch.bfloat16 if retrieval else torch.float16
        self.weights = []
        for layer in model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            # Only SPECTER3's large buckets can combine the projections.
            # Small fp16 GEMMs change reduction order when their output width
            # changes. Keep both reader seeds on their original weight storage.
            if retrieval:
                qkv = torch.cat([m.weight.to(self.dtype) for m in (attn.q_proj, attn.k_proj, attn.v_proj)])
                gate = torch.cat([m.weight.to(self.dtype) for m in (mlp.gate_proj, mlp.up_proj)])
                self.weights.append((qkv, gate, attn.o_proj.weight.to(self.dtype), mlp.down_proj.weight.to(self.dtype)))

    def _norm(self, x: Tensor, module: Any) -> Tensor:
        from . import _fixed_kernels

        out = torch.empty_like(x, dtype=self.dtype)
        _fixed_kernels.norm(x, _inverse(x, module.variance_epsilon), module.weight, out, self.retrieval)
        return out

    def __call__(self, ids: Tensor, mask: Tensor) -> Tensor:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        from . import _fixed_kernels

        b, t = ids.shape
        positions = torch.arange(t, device=ids.device).unsqueeze(0)
        mask = torch.ones((t, t), device=ids.device, dtype=torch.bool).tril_() & mask[:, None, None, :]
        hidden = self.model.embed_tokens(ids)
        cos, sin = self.model.rotary_emb(hidden, positions)
        combine = self.retrieval and b * t >= 1536
        for i, layer in enumerate(self.model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            x = self._norm(hidden, layer.input_layernorm)
            if combine:
                qkv_weight, _, out, down = self.weights[i]
                projected = F.linear(x, qkv_weight)
            else:
                out, down = attn.o_proj.weight, mlp.down_proj.weight
                projected = torch.cat((attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)), dim=-1)
            qkv = projected.view(b, t, 32, 128)
            inv = _inverse(qkv[:, :, :24, :], attn.q_norm.variance_epsilon)
            _fixed_kernels.rotate(qkv, inv, cos, sin, attn.q_norm.weight, attn.k_norm.weight, self.retrieval)
            q, k, v = qkv.transpose(1, 2).split([16, 8, 8], 1)
            h, _ = sdpa_attention_forward(attn, q, k, v, mask, dropout=0.0, scaling=attn.scaling)
            hidden = hidden + F.linear(h.reshape(b, t, 2048), out)
            x = self._norm(hidden, layer.post_attention_layernorm)
            if combine:
                gate, up = F.linear(x, self.weights[i][1]).chunk(2, -1)
            else:
                gate, up = mlp.gate_proj(x), mlp.up_proj(x)
            hidden = hidden + F.linear(F.silu(gate) * up, down)
        return self.model.norm(hidden)


def modern_layer(layer: Any, hidden: Tensor, full: Tensor, local: Tensor, positions: Tensor) -> Tensor:
    """Preserve ModernBERT's attention, residuals and optional compiled MLP."""
    from . import _fixed_kernels

    attn = layer.attn
    b, t, dim = hidden.shape
    qkv = attn.Wqkv(layer.attn_norm(hidden)).view(b, t, 3, 12, 64)
    cos, sin = attn.rotary_emb(qkv, position_ids=positions)
    _fixed_kernels.modern(qkv, cos, sin)
    q, k, v = qkv.transpose(3, 1).unbind(2)
    mask = full if attn.local_attention == (-1, -1) else local
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    hidden = hidden + attn.Wo(out.transpose(1, 2).contiguous().view(b, t, dim))
    mlp = layer.compiled_mlp(hidden) if layer.config.reference_compile else layer.mlp(layer.mlp_norm(hidden))
    return hidden + mlp


@torch.inference_mode()
def prepare(encoder: Any, *, retrieval: bool) -> Forward | None:
    """Build an encoder only for the deployed layouts and a supported CUDA stack."""
    device = next(encoder.parameters()).device
    if not torch.version.cuda or device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    is_qwen = isinstance(encoder, transformers.Qwen3Model)
    cfg: Any = encoder.config
    if is_qwen:
        width = 1024 if retrieval else 2048
        if (
            (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
            != (width, width * 3, 16, 8, 128)
            or cfg.hidden_act != "silu"
            or cfg.attention_bias
            or any(
                layer.self_attn.q_norm.variance_epsilon != layer.self_attn.k_norm.variance_epsilon
                for layer in encoder.layers
            )
        ):
            return None
    elif (
        not isinstance(encoder, transformers.ModernBertModel)
        or retrieval
        or (cfg.hidden_size, cfg.num_attention_heads) != (768, 12)
    ):
        return None
    if any(not p.is_contiguous() for p in encoder.parameters()):
        return None
    try:
        from . import _fixed_kernels
    except (ImportError, OSError) as error:
        _LOG.info("Using standard CUDA graphs without Triton (%s)", error)
        return None
    if is_qwen:
        try:
            kernel: Forward = _Qwen(encoder, retrieval)
        except torch.cuda.OutOfMemoryError:
            _LOG.warning("Insufficient space for combined projections, using standard CUDA graphs")
            return None
    else:
        from .serving import _modern_hidden

        def modern(ids: Tensor, mask: Tensor) -> Tensor:
            return _modern_hidden(encoder, ids, mask, optimized=True)

        kernel = modern

    def run(ids: Tensor, mask: Tensor) -> Tensor:
        try:
            return kernel(ids, mask)
        except _fixed_kernels.TritonError as error:
            # Use the same per-shape eager fallback as other graph capture errors.
            raise RuntimeError("Could not compile fixed-shape CUDA kernels") from error

    return run
