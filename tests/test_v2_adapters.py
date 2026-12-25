"""CPU tests of the actual Qwen projection layout and merge semantics."""

from __future__ import annotations

import copy

import pytest
import torch
from s2aff.v2 import TAU, adapters
from s2aff.v2.reader import Reader
from transformers import Qwen3Config, Qwen3Model


def make_reader(*, real=False):
    cfg = Qwen3Config(
        vocab_size=151936 if real else 128,
        hidden_size=2048 if real else 64,
        intermediate_size=6144 if real else 128,
        num_hidden_layers=28 if real else 2,
        num_attention_heads=16 if real else 4,
        num_key_value_heads=8 if real else 2,
        head_dim=128 if real else 16,
        use_cache=False,
        rope_theta=1_000_000,
    )
    return Reader(Qwen3Model(cfg), cfg.hidden_size, pad=0)


def test_qwen_17b_parameter_counts():
    """Use real module shapes without allocating a 7 GB copy of the model on CI."""
    with torch.device("meta"):
        model = make_reader(real=True)
        assert adapters.apply(model) == 196
        params = adapters.trainable_state(model)
        assert len(params) == 395
        assert sum(p.numel() for p in params.values()) == 34_869_249
        assert sum(p.numel() for p in model.parameters()) == 1_755_442_177
        assert {k for k in params if ".lora_" not in k} == {"head.weight", "head.bias", "encoder.norm.weight"}
        assert adapters.merge(model) == 196
        assert len(model.state_dict()) == 312


def test_optimizer_merge_and_reload():
    torch.manual_seed(20261216)
    model = make_reader()
    plain = copy.deepcopy(model)
    layout = {name: tuple(p.shape) for name, p in model.state_dict().items()}
    assert adapters.apply(model) == 14
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, adapters.LoRALinear):
                layer.lora_B.normal_(0, 0.02)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ids = torch.randint(1, 128, (200, 10))

    def logits(reader, x):
        hidden = reader.encoder(input_ids=x).last_hidden_state[:, -1].float()
        return reader.head(hidden).flatten()

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    logits(model, ids[:8]).mean().backward()
    opt.step()
    for name, p in model.named_parameters():
        assert torch.equal(before[name], p) == (not p.requires_grad)
    state = adapters.trainable_state(model)
    adapters.apply(plain)
    with pytest.raises(ValueError, match="keys"):
        adapters.load_trainable(plain, {**state, "wrong": torch.ones(1)})
    adapters.load_trainable(plain, state)
    model.eval()
    plain.eval()
    with torch.no_grad():
        expected = logits(model, ids)
        assert torch.equal(expected, logits(plain, ids))
        assert adapters.merge(plain) == 14
        assert {k: tuple(v.shape) for k, v in plain.state_dict().items()} == layout
        assert (expected - logits(plain, ids)).abs().max().item() < 1e-5
        model.encoder.half()
        plain.encoder.half()
        a = logits(model, ids).sigmoid() >= TAU
        b = logits(plain, ids).sigmoid() >= TAU
        assert a.any() and not a.all()
        assert (a != b).sum().item() == 0
        with pytest.raises(ValueError, match="fp32"):
            adapters.merge(model)


def test_bad_layout_is_rejected_before_freezing():
    reader = make_reader()
    del reader.encoder.layers[1].self_attn.k_proj
    with pytest.raises(ValueError, match="seven"):
        adapters.apply(reader)
    assert all(p.requires_grad for p in reader.parameters())
