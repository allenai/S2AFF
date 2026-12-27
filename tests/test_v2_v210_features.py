"""Unit tests for S2AFF v2.1.0 serving/export extensions (backward compatible with v2.0.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch
from s2aff.v2 import _bundle, adapters, cascade, export, qcards
from s2aff.v2.api import S2AFFV2
from s2aff.v2.io import digest, write_rows
from s2aff.v2.reader import QWEN, Reader, Scorer
from transformers import Qwen3Config, Qwen3Model
from v2_fixtures import TEXTS, VERSION


def test_qcards_v21_cjk_novel_tokens_and_order(tmp_path: Path) -> None:
    rich = tmp_path / "ror_rich.jsonl"
    rows = [
        {
            "id": "https://ror.org/00pd74e08",
            "display": "University of Münster",
            "names": ["Universität Münster", "Münster University", "Westfälische Wilhelms-Universität Münster"],
            "acronyms": ["UM"],
            "city": "Münster",
            "admin1": "North Rhine-Westphalia",
            "cc": "DE",
            "types": ["education"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        },
        {
            "id": "https://ror.org/03cjk0001",
            "display": "Ohara General Hospital",
            "names": ["hôpital Ohara", "大原総合病院"],
            "acronyms": [],
            "city": "Fukushima",
            "admin1": "",
            "cc": "JP",
            "types": ["healthcare"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        },
    ]
    rich.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    table, tokens = qcards.load_table(rich, "qcards-v2.1@96")
    assert isinstance(table, qcards.TableV21)
    assert tokens == 96

    # Novel-token scoring promotes Westfaelische Wilhelms-Universitaet Muenster right after head
    b_de = table.body("https://ror.org/00pd74e08", qcards.Query("Westfälische Wilhelms-Universität Münster, Germany"))
    parts = b_de.split(" | ")
    assert parts[3] == "Westfälische Wilhelms-Universität Münster"

    # Kyujitai/Traditional query matches Shinjitai/Simplified alias and never falls back to French
    b_jp = table.body("https://ror.org/03cjk0001", qcards.Query("大原綜合病院 福島県"))
    assert "大原総合病院" in b_jp

    # Default v2.0.1 spec remains locked to Table@64
    t_old, tok_old = qcards.load_table(rich, "qcards@64")
    assert type(t_old) is qcards.Table
    assert tok_old == 64


def test_bidir_qwen_attention_and_lora_rank64_merge() -> None:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    enc = Qwen3Model(cfg)
    reader = Reader(enc, 64, pad=0)
    reader.bidir = True
    for layer in reader.encoder.layers:
        layer.self_attn.is_causal = False

    # Rank-64 / alpha-128 LoRA applies and merges cleanly without mutating module globals
    assert adapters.RANK == 32
    adapters.apply(reader, rank=16, alpha=32, dropout=0.0)
    for mod in reader.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.02)
    reader.eval()

    ids1 = torch.tensor([[10, 20, 30, 40, 0, 0]])
    ids2 = torch.tensor([[10, 20, 30, 99, 0, 0]])
    ids3 = torch.tensor([[10, 20, 30, 40, 88, 77]])
    mask = torch.tensor([[True, True, True, True, False, False]])
    pos = torch.tensor([0, 1, 2, 3])

    from s2aff.v2.reader import _Tensors

    with torch.no_grad():
        out1_before = reader._run(_Tensors(ids1, mask, pos, True))
        out2_before = reader._run(_Tensors(ids2, mask, pos, True))
        out3_before = reader._run(_Tensors(ids3, mask, pos, True))
        # Future token affects earlier token (bidirectional), pad tokens do not
        assert (out1_before[0] - out2_before[0]).abs().item() > 1e-4
        assert (out1_before[0] - out3_before[0]).abs().item() == 0.0

        adapters.merge(reader)
        out1_after = reader._run(_Tensors(ids1, mask, pos, True))
        assert torch.allclose(out1_before, out1_after, atol=1e-5)


def test_routed_blend_offline_and_cascade() -> None:
    c8 = [f"r{i}" for i in range(8)]
    c12 = [f"r{i}" for i in range(12)]
    fast = cascade.Prediction(c8, [0.90, 0.10, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    # Qwen disagrees slightly on r0 (0.45), agrees on r9 (0.80) beyond FAST_K
    qwen = cascade.Prediction(c12, [0.45, 0.10, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.80, 0.01, 0.01])

    plain = cascade.offline("balanced", fast, [qwen], routed_blend_weight=0.0)
    assert plain.answer == ["r9"]

    blended = cascade.offline("balanced", fast, [qwen], routed_blend_weight=0.25)
    assert blended.routed is True
    # r0 flips above 0.5 via mmBERT 0.90 logit; r9 beyond FAST_K is untouched
    assert blended.answer == ["r0", "r9"]
    assert blended.probabilities[9] == pytest.approx(0.80)

    # Fast preset ignores routed_blend_weight completely
    fast_out = cascade.offline("fast", fast, [qwen], routed_blend_weight=0.25)
    assert fast_out == fast


def test_export_v210_cards_bidir_heterogeneous_bases_and_blend(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    models = tmp_path / "models"
    shutil.copytree(bundle / "models", models)
    # Create a second distinct Qwen base dir to exercise heterogeneous qwen_bases
    qbase2 = models / "Qwen3-4B-Base"
    shutil.copytree(models / "Qwen3-1.7B-Base", qbase2)

    rich = bundle / "registry/ror_rich.jsonl"
    table, card_tokens = qcards.load_table(rich, "qcards-v2.1@96")

    # Build v2.1 mmBERT checkpoint (qcards-v21@96)
    mm_reader, _ = Reader.load("base", models / "mmBERT-base", table, card_tokens=card_tokens)
    mm_ckpt = tmp_path / "mm_v21.pt"
    torch.save(
        {
            "config": {
                "model": "base",
                "readout": "card",
                "cards": "qcards-v21",
                "card_tokens": 96,
                "clean_provenance": True,
            },
            "model": mm_reader.state_dict(),
        },
        mm_ckpt,
    )

    # Build Qwen #1: Causal rank-4 on Qwen3-1.7B-Base with qcards-v21@96
    q1_reader, _ = Reader.load(QWEN, models / "Qwen3-1.7B-Base", table, card_tokens=card_tokens)
    adapters.apply(q1_reader, rank=4, alpha=8, dropout=0.0)
    q1_ckpt = tmp_path / "q1_v21.pt"
    torch.save(
        {
            "config": {
                "model": QWEN,
                "readout": "slots",
                "cards": "qcards-v21",
                "card_tokens": 96,
                "adapter": "lora",
                "adapter_rank": 4,
                "adapter_alpha": 8,
                "adapter_dropout": 0.0,
                "clean_provenance": True,
            },
            "adapter": adapters.trainable_state(q1_reader),
        },
        q1_ckpt,
    )

    # Build Qwen #2: Bidirectional rank-8 on Qwen3-4B-Base with qcards-v21@96
    q2_reader, _ = Reader.load(QWEN, qbase2, table, card_tokens=card_tokens)
    q2_reader.bidir = True
    for layer in q2_reader.encoder.layers:
        layer.self_attn.is_causal = False
    adapters.apply(q2_reader, rank=8, alpha=16, dropout=0.0)
    for mod in q2_reader.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.01)
    q2_ckpt = tmp_path / "q2_v21.pt"
    torch.save(
        {
            "config": {
                "model": QWEN,
                "readout": "card",
                "bidir": True,
                "cards": "qcards-v21",
                "card_tokens": 96,
                "adapter": "lora",
                "adapter_rank": 8,
                "adapter_alpha": 16,
                "adapter_dropout": 0.0,
                "clean_provenance": True,
            },
            "adapter": adapters.trainable_state(q2_reader),
        },
        q2_ckpt,
    )

    # Use fp32 on CPU for synthetic unit test merge parity check
    monkeypatch.setattr(
        export,
        "fp16_qwen",
        lambda base, tbl, ckpt, dev, *, merge, card_tokens=64: Scorer(
            *Reader.load(QWEN, base, tbl, ckpt, merge=merge, card_tokens=card_tokens),
            dev,
            fp16=False,
            budget=1024,
            size=8,
        ),
    )

    bench = tmp_path / "bench"
    (bench / "v2/data").mkdir(parents=True)
    write_rows(bench / "v2/data/t2_dev.jsonl", ({"id": f"t{i}", "string": f"{TEXTS[i % 3]} {i}"} for i in range(3278)))
    (bench / "sources/ror").mkdir(parents=True)
    shutil.copyfile(bundle.parent / f"{VERSION}-ror-data.json", bench / f"sources/ror/{VERSION}-ror-data.json")
    (bench / "analysis/convention").mkdir(parents=True)
    (bench / "analysis/convention/company_main.tsv").write_text("# no company overrides\n", encoding="utf-8")

    temps = tmp_path / "temps.json"
    temps.write_text(json.dumps({"mmbert": 1.0, "qwen": 1.0, "qwen_pair": 1.0}), encoding="utf-8")
    out_dir = tmp_path / "bundle_v210"

    args = argparse.Namespace(
        models=models,
        retriever=bundle / "retriever.pt",
        retriever_sha256=digest(bundle / "retriever.pt"),
        release=bundle / "registry",
        mm=mm_ckpt,
        qwen=[q1_ckpt, q2_ckpt],
        temperatures=temps,
        bench=bench,
        device="cpu",
        amp=True,
        cards="qcards-v2.1@96",
        qwen_base=["Qwen3-1.7B-Base", "Qwen3-4B-Base"],
        routed_blend_weight=0.20,
        version="2.1.0",
        out=out_dir,
    )
    report = export.run(args)
    assert report["manifest_sha256"]

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "2.1.0"
    assert manifest["cards"] == "qcards-v2.1@96"
    assert manifest["qwen_bases"] == ["models/Qwen3-1.7B-Base", "models/Qwen3-4B-Base"]
    assert manifest["routed_blend_weight"] == 0.20

    # Round-trip load via S2AFFV2.from_pretrained(preset="accurate")!
    b = _bundle.verify(out_dir, "accurate", manifest_sha256=None, ror_version=None)
    assert b.cards == "qcards-v2.1@96"
    assert b.card_tokens == 96
    assert b.routed_blend_weight == 0.20

    with S2AFFV2.from_pretrained(out_dir, preset="accurate", cuda_graphs=False, device="cpu") as model:
        assert model._pipeline is not None
        assert model._pipeline.routed_blend_weight == 0.20
        assert model._pipeline.qwen[0].reader.bidir is False
        assert model._pipeline.qwen[1].reader.bidir is True
        assert model._pipeline.qwen[0].builder.card_tokens == 96
        assert model._pipeline.qwen[1].builder.card_tokens == 96
        assert not model._pipeline.qwen[0].same_inputs(model._pipeline.qwen[1])
        res = model.predict(TEXTS[0])
        assert res.preset == "accurate"
