"""Qwen3 LoRA adapters and fp32 merging, compatible with the v2.1 artifacts."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK = 32
ALPHA = 64
DROPOUT = 0.05


class LoRALinear(nn.Module):
    """Frozen linear layer and its LoRA update used in Qwen3 training and shared-base serving."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = RANK,
        alpha: float = ALPHA,
        dropout: float = DROPOUT,
        allow_fp16: bool = False,
    ) -> None:
        super().__init__()
        if base.weight.dtype != torch.float32 and not (allow_fp16 and base.weight.dtype == torch.float16):
            raise ValueError("Apply LoRA to the fp32 base before serving conversion")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        self._folded_scale = False
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def fold_scale(self) -> None:
        """Fold ``alpha / rank`` into ``lora_B`` for eval-only serving to avoid a per-layer mul kernel."""
        if not self._folded_scale:
            with torch.no_grad():
                self.lora_B.mul_(self.alpha / self.rank)
            self._folded_scale = True

    def forward(self, x: Tensor) -> Tensor:
        """Preserve the base bias exactly once."""
        if not self.training:
            update = F.linear(F.linear(x, self.lora_A), self.lora_B)
            return self.base(x) + (update if self._folded_scale else update * (self.alpha / self.rank))
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * (self.alpha / self.rank)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Fold the update before decreasing serving precision, even under autocast."""
        if self._folded_scale:
            raise ValueError("Cannot merge LoRA weights after fold_scale()")
        if any(p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("Merging requires fp32 base and adapter weights")
        with torch.autocast("cuda" if self.base.weight.is_cuda else "cpu", enabled=False):
            self.base.weight.add_((self.lora_B @ self.lora_A) * (self.alpha / self.rank))
        return self.base


def apply(reader: nn.Module, *, rank: int = RANK, alpha: float = ALPHA, dropout: float = DROPOUT) -> int:
    """Wrap all seven projections of every decoder layer and train head and final norm."""
    encoder = reader.get_submodule("encoder")
    norm = encoder.get_submodule("norm")
    head = reader.get_submodule("head")
    blocks = encoder.get_submodule("layers")
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for block in blocks.children():
        found = []
        for path, layer in block.named_modules():
            parent, _, name = path.rpartition(".")
            if name in TARGETS and isinstance(layer, nn.Linear):
                found.append(name)
                targets.append((block.get_submodule(parent), name, layer))
        if sorted(found) != sorted(TARGETS):
            raise ValueError("Expected exactly seven Qwen projections in every layer")
    if not targets or any(p.dtype != torch.float32 for p in reader.parameters()):
        raise ValueError("LoRA requires a non-empty fp32 decoder")
    reader.requires_grad_(False)
    for module, name, projection in targets:
        setattr(module, name, LoRALinear(projection, rank=rank, alpha=alpha, dropout=dropout))
    head.requires_grad_(True)
    norm.requires_grad_(True)
    return len(targets)


def trainable_state(reader: nn.Module) -> dict[str, Tensor]:
    """Return adapter, norm and head tensors only, without optimizer state."""
    return {name: p.detach() for name, p in reader.named_parameters() if p.requires_grad}


def load_trainable(reader: nn.Module, state: Mapping[str, Tensor]) -> None:
    """Reject missing, extra, or incompatible tensors before modifying the reader."""
    expected = trainable_state(reader)
    if expected.keys() != state.keys() or not any(key.endswith(".lora_A") for key in expected):
        raise ValueError("Adapter keys differ from the wrapped reader")
    for key, tensor in state.items():
        if tensor.shape != expected[key].shape or tensor.dtype != torch.float32:
            raise ValueError(f"Incompatible adapter tensor {key}")
    reader.load_state_dict(state, strict=False)


def merge(reader: nn.Module) -> int:
    """Restore the exact plain-reader state layout in place."""
    layers = [(name, layer) for name, layer in reader.named_modules() if isinstance(layer, LoRALinear)]
    if not layers or any(p.dtype != torch.float32 for p in reader.parameters()):
        raise ValueError("Expected an unmerged fp32 reader with adapters")
    for path, layer in layers:
        parent, _, name = path.rpartition(".")
        setattr(reader.get_submodule(parent), name, layer.merge())
    return len(layers)
