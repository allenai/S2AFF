"""Small local Transformers snapshots and a complete deterministic serving bundle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from s2aff.v2 import adapters
from s2aff.v2.io import digest
from s2aff.v2.reader import MMBERT, QWEN, Reader
from s2aff.v2.refresh import rebuild_v2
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
        ModernBertModel(ModernBertConfig(**cfg, cls_token_id=2, sep_token_id=3)).save_pretrained(base)


def write_manifest(root: Path, **overrides: Any) -> None:
    """Hash all actual files, allowing isolated tests to vary individual fields."""
    manifest = {
        "ror_version": VERSION,
        "tau": 0.5,
        "version": "2.1.0",
        "cards": "qcards-v2.1@96",
        "qwen_bases": ["models/Qwen3-4B-Base"] * 2,
        "shared_qwen_base": "qwen_base.pt",
        "shared_name_guard": json.loads((root / "registry/manifest.json").read_bytes())["shared_name_guard"],
        "routing_sharpen": {"balanced": 1.5, "accurate": 1.1},
        "routed_blend_weight": {"balanced": 0.25, "accurate": 0.0},
        "second_reader_band": [0.1, 0.9],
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
    root.mkdir()
    models = work / "models"
    retriever = models / "specter3-base"
    snapshot(retriever, QWEN)
    snapshot(models / "mmBERT-base", MMBERT)
    snapshot(models / "Qwen3-4B-Base", QWEN)
    model = Retriever(Qwen3Model.from_pretrained(retriever), pad=0)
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
    records[9]["external_ids"] = [{"type": "grid", "all": ["grid.1234.a"]}]
    dump.write_text(json.dumps(records), encoding="utf8")
    release = work / "release"
    rebuild_v2(dump, retriever, root / "retriever.pt", release)
    (root / "registry").mkdir()
    for name in ("manifest.json", "index.pt", "ror_rich.jsonl"):
        shutil.copyfile(release / name, root / "registry" / name)
    shutil.copyfile(release / "shared_names.json", root / "shared_names.json")
    shutil.copytree(models, root / "models", ignore=shutil.ignore_patterns("*.safetensors"))
    mm = Reader(ModernBertModel.from_pretrained(models / "mmBERT-base"), 32, 0)
    with torch.no_grad():
        mm.head.weight.zero_()
        mm.head.bias.zero_()
    config = {"model": MMBERT, "readout": "card", "cards": "qcards-v21", "card_tokens": 96}
    torch.save({"config": config, "model": mm.state_dict()}, root / "mmbert.pt")
    base = models / "Qwen3-4B-Base"
    encoder = Qwen3Model.from_pretrained(base).half()
    config = {"model": QWEN, "base_config_sha256": digest(base / "config.json")}
    torch.save({"config": config, "encoder": encoder.state_dict()}, root / "qwen_base.pt")
    for i, name in enumerate(("qwen.pt", "qwen2.pt")):
        make_adapter(root, root / name, i, bidir=i == 0, constant=True)
    write_manifest(root)
    return root


def make_adapter(root: Path, dest: Path, seed: int, *, bidir: bool = True, constant: bool = False) -> None:
    """Create original fp32 adapters or compact serving adapters with predictable logits."""
    base = root.parent / "models/Qwen3-4B-Base"
    reader = Reader(Qwen3Model.from_pretrained(base), 32, 0)
    generator = torch.Generator().manual_seed(seed)
    rank = 64 if bidir else 32
    adapters.apply(reader, rank=rank, alpha=rank * 2)
    with torch.no_grad():
        reader.head.weight.normal_(0, 0 if constant else 0.025, generator=generator)
        reader.head.bias.fill_(2 if bidir else -1)
        for layer in reader.modules():
            if isinstance(layer, adapters.LoRALinear):
                layer.lora_A.normal_(0, 0.025, generator=generator)
                layer.lora_B.normal_(0, 0.01, generator=generator)
    config = {
        "model": QWEN,
        "readout": "card" if bidir else "slots",
        "cards": "qcards-v21",
        "card_tokens": 96,
        "adapter": "lora",
        "adapter_rank": rank,
        "adapter_alpha": rank * 2,
        "adapter_dropout": adapters.DROPOUT,
        "base_config_sha256": digest(base / "config.json"),
    }
    if bidir:
        config["bidir"] = True
    if constant:
        reader.encoder.half()
    torch.save({"config": config, "adapter": adapters.trainable_state(reader)}, dest)
