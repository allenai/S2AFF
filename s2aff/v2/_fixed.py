"""Fixed-shape inference for the three certified CUDA encoders.

The graph owns all derived projection weights. Model parameters and forward
methods are never replaced, so eager calls, training, and other stages remain
independent. Unsupported layouts use the regular Transformers implementation.

The one exception is :class:`FusedQwen`, used only in fast mode: it moves each
layer's q/k/v and gate/up weights into one buffer per group and rebinds the
parameters as views of it. Values, shapes and module forwards stay the same, so
eager Transformers calls give the same results; only the storage is shared.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from typing import Any, ClassVar

import torch
import transformers
from torch import Tensor
from torch.nn import functional as F

_LOG = logging.getLogger(__name__)
Forward = Callable[[Tensor, Tensor], Tensor]


class KernelError(RuntimeError):
    """A Triton kernel failed to compile or launch. Callers fall back to the reference encoder."""


def triton_errors() -> tuple[type[Exception], ...]:
    """Triton's own error type, which is not a RuntimeError, or nothing when Triton is unavailable."""
    try:
        from ._fixed_kernels import TritonError
    except (ImportError, OSError):
        return ()
    return (TritonError,)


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
        is_causal = bool(self.model.layers[0].self_attn.is_causal)
        if is_causal:
            mask = torch.ones((t, t), device=ids.device, dtype=torch.bool).tril_() & mask[:, None, None, :]
        else:
            mask = mask[:, None, None, :].expand(b, 1, t, t)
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


def _base_linear(module: Any) -> Any:
    from .adapters import LoRALinear

    return module.base if isinstance(module, LoRALinear) else module


class FusedQwen(_Qwen):
    """Fast mode: an fp16 Qwen3 reader (1.7B or 4B, merged or shared-base LoRA) with fused QKV and gate/up GEMMs.

    Not bit-identical to the reference, since a wider GEMM can change the reduction
    order. The original projection weights become row views of the fused weights, so
    fusion needs no extra memory (and shared frozen base linears are fused once across
    readers).
    """

    _registry: ClassVar[weakref.WeakKeyDictionary[Any, FusedQwen]] = weakref.WeakKeyDictionary()
    _base_fused: ClassVar[weakref.WeakKeyDictionary[Any, Tensor]] = weakref.WeakKeyDictionary()

    def __init__(self, model: Any, shapes: frozenset[tuple[int, int]]) -> None:
        from .adapters import LoRALinear

        super().__init__(model, retrieval=False)
        # The registry keys on the model, so a strong reference here would keep it alive forever.
        self.model = weakref.proxy(model)
        self.shapes = shapes
        self.failed = False
        cfg: Any = model.config
        self.q_heads = int(cfg.num_attention_heads)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.total_heads = self.q_heads + 2 * self.kv_heads
        self.qk_heads = self.q_heads + self.kv_heads
        self.q_dim = self.q_heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.inter_dim = int(cfg.intermediate_size)
        self.loras: list[
            tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None
        ] = []

        def _fuse_base(group: tuple[Any, ...]) -> Tensor:
            leader = group[0]
            existing = self._base_fused.get(leader)
            if existing is not None and _views(existing, group):
                return existing
            fused = torch.cat([m.weight for m in group])
            at = 0
            for m in group:
                n = m.weight.shape[0]
                m.weight.data = fused[at : at + n]
                at += n
            self._base_fused[leader] = fused
            return fused

        def _scaled_b(layer: LoRALinear) -> Tensor:
            if layer._folded_scale:
                return layer.lora_B
            return (layer.lora_B * (layer.alpha / layer.rank)).contiguous()

        with torch.no_grad():
            for layer in model.layers:
                attn, mlp = layer.self_attn, layer.mlp
                q_b, k_b, v_b, o_b = (
                    _base_linear(attn.q_proj),
                    _base_linear(attn.k_proj),
                    _base_linear(attn.v_proj),
                    _base_linear(attn.o_proj),
                )
                g_b, u_b, d_b = _base_linear(mlp.gate_proj), _base_linear(mlp.up_proj), _base_linear(mlp.down_proj)
                qkv = _fuse_base((q_b, k_b, v_b))
                gate = _fuse_base((g_b, u_b))
                self.weights.append((qkv, gate, o_b.weight, d_b.weight))

                if isinstance(attn.q_proj, LoRALinear):
                    aqkv = torch.cat([attn.q_proj.lora_A, attn.k_proj.lora_A, attn.v_proj.lora_A], dim=0).contiguous()
                    agu = torch.cat([mlp.gate_proj.lora_A, mlp.up_proj.lora_A], dim=0).contiguous()
                    self.loras.append(
                        (
                            aqkv,
                            _scaled_b(attn.q_proj),
                            _scaled_b(attn.k_proj),
                            _scaled_b(attn.v_proj),
                            attn.o_proj.lora_A,
                            _scaled_b(attn.o_proj),
                            agu,
                            _scaled_b(mlp.gate_proj),
                            _scaled_b(mlp.up_proj),
                            mlp.down_proj.lora_A,
                            _scaled_b(mlp.down_proj),
                        )
                    )
                else:
                    self.loras.append(None)

    @classmethod
    def of(cls, model: Any, shapes: frozenset[tuple[int, int]]) -> FusedQwen:
        """Fuse an encoder once. Readers that share the encoder share its fused weights."""
        fused = cls._registry.get(model)
        if fused is None or not fused.valid():
            fused = cls._registry[model] = cls(model, shapes)
        return fused

    def valid(self) -> bool:
        """True while every projection is still a view of its fused weight and no kernel has failed."""
        return not self.failed and all(
            _views(
                qkv,
                (
                    _base_linear(layer.self_attn.q_proj),
                    _base_linear(layer.self_attn.k_proj),
                    _base_linear(layer.self_attn.v_proj),
                ),
            )
            and _views(gate, (_base_linear(layer.mlp.gate_proj), _base_linear(layer.mlp.up_proj)))
            and _base_linear(layer.self_attn.o_proj).weight is out
            and _base_linear(layer.mlp.down_proj).weight is down
            for layer, (qkv, gate, out, down) in zip(self.model.layers, self.weights, strict=True)
        )

    def __call__(self, ids: Tensor, mask: Tensor) -> Tensor:
        # Triton launches on the current CUDA device, which may differ from the input's.
        with torch.cuda.device(ids.device):
            try:
                return self._forward(ids, mask)
            except triton_errors() as error:
                self.failed = True
                raise KernelError("Could not compile fused Qwen kernels") from error

    def _forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        from . import _fixed_kernels

        b, t = ids.shape
        positions = torch.arange(t, device=ids.device).unsqueeze(0)
        is_causal = bool(self.model.layers[0].self_attn.is_causal)
        if is_causal:
            mask = torch.ones((t, t), device=ids.device, dtype=torch.bool).tril_() & mask[:, None, None, :]
        else:
            mask = mask[:, None, None, :].expand(b, 1, t, t)
        hidden = self.model.embed_tokens(ids)
        cos, sin = self.model.rotary_emb(hidden, positions)
        q_dim, kv_dim, inter = self.q_dim, self.kv_dim, self.inter_dim
        for layer, (qkv_weight, gate_weight, out, down), lora in zip(
            self.model.layers, self.weights, self.loras, strict=True
        ):
            attn = layer.self_attn
            x = self._norm(hidden, layer.input_layernorm)
            qkv_flat = F.linear(x, qkv_weight)
            if lora is not None:
                aqkv, qb, kb, vb, oa, ob, agu, gb, ub, da, db = lora
                aq, ak, av = F.linear(x, aqkv).chunk(3, dim=-1)
                qkv_flat[..., :q_dim].add_(F.linear(aq, qb))
                qkv_flat[..., q_dim : q_dim + kv_dim].add_(F.linear(ak, kb))
                qkv_flat[..., q_dim + kv_dim :].add_(F.linear(av, vb))
            qkv = qkv_flat.view(b, t, self.total_heads, self.head_dim)
            inv = _inverse(qkv[:, :, : self.qk_heads, :], attn.q_norm.variance_epsilon)
            _fixed_kernels.rotate(qkv, inv, cos, sin, attn.q_norm.weight, attn.k_norm.weight, False)
            q, k, v = qkv.transpose(1, 2).split([self.q_heads, self.kv_heads, self.kv_heads], 1)
            h, _ = sdpa_attention_forward(attn, q, k, v, mask, dropout=0.0, scaling=attn.scaling)
            h_flat = h.reshape(b, t, q_dim)
            if lora is not None:
                hidden = hidden + F.linear(h_flat, out) + F.linear(F.linear(h_flat, oa), ob)
            else:
                hidden = hidden + F.linear(h_flat, out)
            x = self._norm(hidden, layer.post_attention_layernorm)
            gu_flat = F.linear(x, gate_weight)
            if lora is not None:
                ag, au = F.linear(x, agu).chunk(2, dim=-1)
                gu_flat[..., :inter].add_(F.linear(ag, gb))
                gu_flat[..., inter:].add_(F.linear(au, ub))
            gate, up = gu_flat.chunk(2, -1)
            act = F.silu(gate) * up
            if lora is not None:
                hidden = hidden + F.linear(act, down) + F.linear(F.linear(act, da), db)
            else:
                hidden = hidden + F.linear(act, down)
        return self.model.norm(hidden)


def _views(fused: Tensor, modules: tuple[Any, ...]) -> bool:
    """True when the modules' weights are consecutive row blocks of ``fused``, in order."""
    at = fused.data_ptr()
    for module in modules:
        weight = module.weight
        if weight.data_ptr() != at or weight.untyped_storage().data_ptr() != fused.untyped_storage().data_ptr():
            return False
        at += weight.numel() * weight.element_size()
    return at == fused.data_ptr() + fused.numel() * fused.element_size()


def fusable(encoder: Any) -> str | None:
    """Why a Qwen3 reader cannot use fused fast-mode projections, or None."""
    from .adapters import LoRALinear

    if not isinstance(encoder, transformers.Qwen3Model):
        return "expected a Qwen3 reader"
    cfg: Any = encoder.config
    dims = (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
    if (
        dims not in ((2048, 6144, 16, 8, 128), (2560, 9728, 32, 8, 128))
        or cfg.hidden_act != "silu"
        or cfg.attention_bias
        or cfg.use_cache
        or cfg.rope_scaling
        or encoder.has_sliding_layers
        or cfg._attn_implementation != "sdpa"
        or encoder.training
    ):
        return "expected the Qwen3-1.7B or Qwen3-4B reader architecture"
    lora_flags = set()
    for layer in encoder.layers:
        projs = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        )
        for mod in projs:
            is_lora = isinstance(mod, LoRALinear)
            lora_flags.add(is_lora)
            if is_lora and (mod.training or mod.dropout.p != 0.0):
                return "expected eval-mode LoRA with dropout=0.0"
    if len(lora_flags) != 1:
        return "expected uniformly merged or uniformly LoRA-wrapped projections"
    if any(p.dtype != torch.float16 or not p.is_cuda or not p.is_contiguous() for p in encoder.parameters()):
        return "expected contiguous fp16 CUDA Qwen weights"
    if any(
        layer.self_attn.q_norm.variance_epsilon != layer.self_attn.k_norm.variance_epsilon for layer in encoder.layers
    ):
        return "expected equal Q and K norm epsilons"
    return None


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
            raise KernelError("Could not compile fixed-shape CUDA kernels") from error

    return run
