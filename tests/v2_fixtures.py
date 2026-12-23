"""Small local Transformers snapshots and a complete deterministic serving bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import update_ror
from s2aff.v2 import adapters, qcards
from s2aff.v2.io import digest
from s2aff.v2.reader import MMBERT, QWEN, Reader
from s2aff.v2.retriever import Retriever
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

VERSION = "v2.17-2026-12-14"
TEXTS = ["https://ror.org/000000009 North University", "South City University; North City University", ""]


def snapshot(base: Path, model: str) -> None:
    """Build a tiny local model with the same projection names as its production counterpart."""
    torch.manual_seed(0)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "North": 4, "City": 5, "University": 6, "South": 7}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]"
    )
    fast.save_pretrained(base)
    cfg: dict[str, Any] = {
        "vocab_size": len(vocab),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "max_position_embeddings": 2048,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    if model == QWEN:
        Qwen3Model(Qwen3Config(**cfg, head_dim=8, num_key_value_heads=2, use_cache=False)).save_pretrained(base)
    else:
        ModernBertModel(
            ModernBertConfig(**cfg, cls_token_id=2, sep_token_id=3, reference_compile=False)
        ).save_pretrained(base)


def write_manifest(root: Path, **overrides: Any) -> None:
    """Hash all actual files, allowing isolated tests to vary individual fields."""
    manifest = {
        "ror_version": VERSION,
        "tau": 0.5,
        "cards": "qcards@64",
        "retriever_precision": "fp32+bf16",
        "temperatures": {"mmbert": 1, "qwen": 2, "qwen_pair": 0.5},
        "files": {
            p.relative_to(root).as_posix(): digest(p)
            for p in root.rglob("*")
            if p.is_file() and p != root / "manifest.json"
        },
        **overrides,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")


def build_bundle(work: Path) -> Path:
    """Make a real 16-organization index, two reader architectures and three heads."""
    root = work / "bundle"
    models = root / "models"
    retriever = models / "specter3-base"
    snapshot(retriever, QWEN)
    snapshot(models / "mmBERT-base", MMBERT)
    snapshot(models / "Qwen3-1.7B-Base", QWEN)
    model, _ = Retriever.load(retriever)
    config = {
        "base": "specter3-base",
        "query_limit": 512,
        "card_limit": 256,
        "withdrawn": "drop",
        "amp": "bf16",
        "fold_key": "v2",
    }
    torch.save({"config": config, "model": model.state_dict()}, root / "retriever.pt")
    dump = work / f"{VERSION}-ror-data.json"
    records = [
        {
            "id": f"https://ror.org/{i:09d}",
            "names": [
                {"types": ["ror_display"], "value": f"{name} University {i}"},
                *([{"types": ["acronym"], "value": "SCU"}] if i < 2 else []),
            ],
            "locations": [],
            "status": "active",
            "relationships": [],
        }
        for i, name in enumerate(["North", "South", "City", "North City"] * 4)
    ]
    dump.write_text(json.dumps(records), encoding="utf8")
    update_ror.rebuild_v2(dump, retriever, root / "retriever.pt", root / "registry")
    table = qcards.Table(root / "registry/ror_rich.jsonl")
    for role, name, bias in ((MMBERT, "mmbert", 0.0), (QWEN, "qwen", 2.0), (QWEN, "qwen2", -1.0)):
        reader, _ = Reader.load(role, models / ("mmBERT-base" if role == MMBERT else "Qwen3-1.7B-Base"), table)
        with torch.no_grad():
            reader.head.weight.zero_()
            reader.head.bias.fill_(bias)
        readout = "card" if role == MMBERT else "slots"
        config = {"model": role, "readout": readout, "cards": "qcards", "card_tokens": 64}
        torch.save({"config": config, "model": reader.state_dict()}, root / f"{name}.pt")
    write_manifest(root)
    return root


def make_adapter(root: Path, dest: Path, seed: int) -> None:
    """Create a deterministic rank-32 adapter with nonconstant output scores."""
    weights = root / "qwen.pt"
    table = qcards.Table(root / "registry/ror_rich.jsonl")
    reader, _ = Reader.load(QWEN, root / "models/Qwen3-1.7B-Base", table, weights)
    generator = torch.Generator().manual_seed(seed)
    adapters.apply(reader)
    with torch.no_grad():
        reader.head.weight.normal_(0, 0.025, generator=generator)
        for layer in reader.modules():
            if isinstance(layer, adapters.LoRALinear):
                layer.lora_A.normal_(0, 0.025, generator=generator)
                layer.lora_B.normal_(0, 0.01, generator=generator)
    config = {
        "model": QWEN,
        "readout": "slots",
        "cards": "qcards",
        "card_tokens": 64,
        "adapter": "lora",
        "adapter_rank": adapters.RANK,
        "adapter_alpha": adapters.ALPHA,
        "adapter_dropout": adapters.DROPOUT,
    }
    torch.save({"config": config, "adapter": adapters.trainable_state(reader)}, dest)
