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

    # Kyujitai/Traditional, Shinjitai, and Simplified all fold canonically with zero identity entries
    b_jp = table.body("https://ror.org/03cjk0001", qcards.Query("大原綜合病院 福島県"))
    assert "大原総合病院" in b_jp
    assert not any(chr(k) == v for k, v in qcards._CJK_FOLD.items())
    for variants in ("澤沢泽", "濱浜滨", "澁渋涩", "繩縄绳"):
        assert len({qcards._fold_cjk(c) for c in variants}) == 1

    # Default v2.0.1 spec remains locked to Table@64
    t_old, tok_old = qcards.load_table(rich, "qcards@64")
    assert type(t_old) is qcards.Table
    assert tok_old == 64


def test_bidir_qwen_attention_and_lora_rank64_merge() -> None:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    enc = Qwen3Model(cfg)
    reader = Reader(enc, 128, pad=0)
    reader.bidir = True
    for layer in reader.encoder.layers:
        layer.self_attn.is_causal = False

    # Actual rank-64 / alpha-128 LoRA applies and merges cleanly without mutating module globals
    assert adapters.RANK == 32
    assert adapters.ALPHA == 64
    adapters.apply(reader, rank=64, alpha=128, dropout=0.0)
    assert adapters.RANK == 32
    assert adapters.ALPHA == 64
    lora_mods = [m for m in reader.modules() if isinstance(m, adapters.LoRALinear)]
    assert lora_mods and all(m.lora_A.shape[0] == 64 and m.rank == 64 and m.alpha == 128 for m in lora_mods)
    for mod in lora_mods:
        torch.nn.init.normal_(mod.lora_B, std=0.01)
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


def test_qcards_v21_same_script_zero_score_fallback_limit(tmp_path: Path) -> None:
    rich = tmp_path / "ror_rich.jsonl"
    long_ru = "Федеральное государственное бюджетное учреждение длинное название организации без совпадения"
    short_ru = "Короткое имя"
    rows = [
        {
            "id": "https://ror.org/01ru00001",
            "display": "Example Medical Center",
            "names": [long_ru, short_ru, "Example Clinical Institute"],
            "acronyms": [],
            "city": "Moscow",
            "admin1": "",
            "cc": "RU",
            "types": ["facility"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        }
    ]
    rich.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    table, _ = qcards.load_table(rich, "qcards-v2.1@96")
    # Non-Latin query with zero overlap against Cyrillic aliases should pick short fallback (<=40 chars), not long_ru
    b = table.body("https://ror.org/01ru00001", qcards.Query("Example Clinical Institute, АБВГД"))
    assert short_ru in b
    assert long_ru not in b


def test_qwen3_4b_detection_and_validation_guards() -> None:
    from s2aff.v2 import _packed

    with torch.device("meta"):
        enc_4b = Qwen3Model(
            Qwen3Config(
                vocab_size=128,
                hidden_size=2560,
                intermediate_size=9728,
                num_hidden_layers=1,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
            )
        )
        enc_17b = Qwen3Model(
            Qwen3Config(
                vocab_size=128,
                hidden_size=2048,
                intermediate_size=6144,
                num_hidden_layers=1,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=128,
            )
        )
    assert _packed._is_qwen3_4b(enc_4b) is True
    assert _packed._is_qwen3_4b(enc_17b) is False

    # Centralized blend & routing_sharpen validation rejects invalid values across cascade and export
    for bad in (-0.1, 0.51, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="routed_blend_weight"):
            cascade.validate_routed_blend_weight(bad)
    for bad_a in (0.0, 0.49, 2.51, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="routing_sharpen"):
            cascade.validate_routing_sharpen(bad_a)

    # Strict model subpath validation rejects traversal, nested dirs, and Windows separators
    for bad_base in ("../evil", "models/..", "models/a/b", "a\\b", "models/foo\\bar", "models/"):
        with pytest.raises(ValueError):
            export._qwen_base_paths(argparse.Namespace(qwen=[Path("q1.pt")], qwen_base=[bad_base]))


def test_routing_sharpen_and_blend_parity() -> None:
    from s2aff.v2 import LOW

    c12 = [f"r{i}" for i in range(12)]
    c8 = c12[:8]
    # LOW + 0.03 is inside (LOW, HIGH) at a=1.0, but sharpens below LOW at a=1.4 -> no route!
    p_border = [LOW + 0.03, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    # p=0.40 stays uncertain at a=1.4 -> routes AND blends with RAW p_fast (0.92), NOT sharpened!
    p_mid = [0.40, 0.92, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    p_q1 = [0.48, 0.45, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.80, 0.01, 0.01]
    p_q2 = [0.46, 0.43, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.82, 0.01, 0.01]

    assert cascade.is_uncertain(cascade.Prediction(c8, p_border), 1.0) is True
    assert cascade.is_uncertain(cascade.Prediction(c8, p_border), 1.4) is False
    assert cascade.is_uncertain(cascade.Prediction(c8, p_mid), 1.4) is True

    class _Retr:
        def search(self, texts, k, *, rr):
            return [c12[:k] for _ in texts]

    class _PerRowScorer:
        def __init__(self, rows):
            self._rows = rows

        def score(self, texts, lists):
            return [self._rows[t][: len(lst)] for t, lst in zip(texts, lists, strict=True)]

    pipe = cascade.Cascade(
        _Retr(),
        _PerRowScorer({"border": p_border, "mid": p_mid}),
        [_PerRowScorer({"border": p_q1, "mid": p_q1}), _PerRowScorer({"border": p_q2, "mid": p_q2})],
        preset="accurate",
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    out_border, out_mid = pipe.predict(["border", "mid"])
    ref_border = cascade.offline(
        "accurate",
        cascade.Prediction(c8, p_border),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    ref_mid = cascade.offline(
        "accurate",
        cascade.Prediction(c8, p_mid),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    assert out_border == ref_border and out_border.routed is False
    assert out_mid == ref_mid and out_mid.routed is True
    # Blend uses raw p_mid (identical to a=1.0 blend on routed row)
    ref_mid_unsharpened = cascade.offline(
        "accurate",
        cascade.Prediction(c8, p_mid),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.0,
    )
    assert out_mid == ref_mid_unsharpened


def test_long_input_exceeds_1024_tokens_without_truncation(bundle: Path) -> None:
    rich = bundle / "registry/ror_rich.jsonl"
    table, card_tokens = qcards.load_table(rich, "qcards-v2.1@96")
    reader, builder = Reader.load(QWEN, bundle / "models/Qwen3-1.7B-Base", table, card_tokens=card_tokens)
    reader.bidir = True
    for layer in reader.encoder.layers:
        layer.self_attn.is_causal = False
    scorer = Scorer(reader, builder, "cpu", fp16=False, budget=1024, size=8)
    ids = list(table.meta.keys())[:12]
    long_text = " ".join(f"Department_{i} of Research" for i in range(400))
    # Packed sequence exceeds 1024 tokens; must fall back to singleton wide bucket without crashing
    scores = scorer.score([long_text], [ids])
    assert len(scores) == 1 and len(scores[0]) == len(ids)
    assert all(0.0 <= p <= 1.0 for p in scores[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bidirectional graph parity test")
def test_cuda_bidir_qwen_graph_and_retriever_bf16_guard() -> None:
    from s2aff.v2 import serving

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
    )
    enc = Qwen3Model(cfg).cuda().half().eval()
    for layer in enc.layers:
        layer.self_attn.is_causal = False
    ids = torch.randint(1, 100, (2, 16), device="cuda")
    mask = torch.ones((2, 16), dtype=torch.bool, device="cuda")
    mask[0, 12:] = False
    with torch.inference_mode():
        # Reference eager 4D bidirectional attention
        mask4d = mask[:, None, None, :].expand(2, 1, 16, 16)
        ref = enc(input_ids=ids, attention_mask=mask4d).last_hidden_state
        # Fixed-shape serving helper used by CUDA graphs
        got = serving._fixed_hidden(enc, ids, mask)
        assert torch.allclose(ref, got, atol=1e-3, rtol=1e-3)


def test_live_cascade_predict_matches_offline_blend() -> None:
    c12 = [f"r{i}" for i in range(12)]
    c8 = c12[:8]
    p_fast = [0.40, 0.92, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]  # uncertain (0.40 in (0.15, 0.85)) -> routes
    p_q1 = [0.48, 0.45, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.80, 0.01, 0.01]
    p_q2 = [0.46, 0.43, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.82, 0.01, 0.01]

    class _Retr:
        def search(self, texts, k, *, rr):
            return [c12[:k] for _ in texts]

    class _FixedScorer:
        def __init__(self, probs):
            self._probs = probs

        def score(self, texts, lists):
            return [self._probs[: len(lst)] for lst in lists]

    pipe = cascade.Cascade(
        _Retr(),
        _FixedScorer(p_fast),
        [_FixedScorer(p_q1), _FixedScorer(p_q2)],
        preset="accurate",
        routed_blend_weight=0.25,
    )
    (live,) = pipe.predict(["Some University"])
    ref = cascade.offline(
        "accurate",
        cascade.Prediction(c8, p_fast),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
    )
    assert live == ref
    assert live.answer == ["r1", "r9"]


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
    # Create a second Qwen base dir with DISTINCT architecture dimensions to exercise heterogeneous qwen_bases
    qbase2 = models / "Qwen3-4B-Base"
    shutil.copytree(models / "Qwen3-1.7B-Base", qbase2)
    cfg1 = json.loads((models / "Qwen3-1.7B-Base/config.json").read_text(encoding="utf-8"))
    cfg2 = dict(cfg1, hidden_size=cfg1["hidden_size"] * 2, intermediate_size=cfg1["intermediate_size"] * 2)
    (qbase2 / "config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    torch.manual_seed(1)
    distinct_enc = Qwen3Model(Qwen3Config(**cfg2))
    distinct_enc.save_pretrained(qbase2)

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
        routing_sharpen=1.4,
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
    assert manifest["routing_sharpen"] == 1.4

    # Round-trip load via S2AFFV2.from_pretrained(preset="accurate")!
    b = _bundle.verify(out_dir, "accurate", manifest_sha256=None, ror_version=None)
    assert b.cards == "qcards-v2.1@96"
    assert b.card_tokens == 96
    assert b.routed_blend_weight == 0.20
    assert b.routing_sharpen == 1.4

    with S2AFFV2.from_pretrained(out_dir, preset="accurate", cuda_graphs=False, device="cpu") as model:
        assert model._pipeline is not None
        assert model._pipeline.routed_blend_weight == 0.20
        assert model._pipeline.routing_sharpen == 1.4
        assert model._pipeline.qwen[0].reader.bidir is False
        assert model._pipeline.qwen[1].reader.bidir is True
        assert (
            model._pipeline.qwen[0].reader.encoder.config.hidden_size
            != model._pipeline.qwen[1].reader.encoder.config.hidden_size
        )
        assert model._pipeline.qwen[0].builder.card_tokens == 96
        assert model._pipeline.qwen[1].builder.card_tokens == 96
        assert not model._pipeline.qwen[0].same_inputs(model._pipeline.qwen[1])
        res = model.predict(TEXTS[0])
        assert res.preset == "accurate"


def test_shared_qwen_base_export_serving_and_pointer_sharing(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    models = tmp_path / "models"
    shutil.copytree(bundle / "models", models)
    rich = bundle / "registry/ror_rich.jsonl"
    table, card_tokens = qcards.load_table(rich, "qcards-v2.1@96")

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

    torch.manual_seed(7)
    # Qwen #1: Bidirectional rank-8 on shared base
    q1_reader, _ = Reader.load(QWEN, models / "Qwen3-1.7B-Base", table, card_tokens=card_tokens)
    q1_reader.bidir = True
    for layer in q1_reader.encoder.layers:
        layer.self_attn.is_causal = False
    adapters.apply(q1_reader, rank=8, alpha=16, dropout=0.0)
    for mod in q1_reader.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.01)
    q1_ckpt = tmp_path / "q1_bi.pt"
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
            "adapter": adapters.trainable_state(q1_reader),
        },
        q1_ckpt,
    )

    # Qwen #2: Causal rank-4 on the EXACT same base
    q2_reader, _ = Reader.load(QWEN, models / "Qwen3-1.7B-Base", table, card_tokens=card_tokens)
    adapters.apply(q2_reader, rank=4, alpha=8, dropout=0.0)
    for mod in q2_reader.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.01)
    q2_ckpt = tmp_path / "q2_ca.pt"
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
            "adapter": adapters.trainable_state(q2_reader),
        },
        q2_ckpt,
    )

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
    out_dir = tmp_path / "bundle_shared"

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
        qwen_base=["Qwen3-1.7B-Base"],
        shared_qwen_base=True,
        routed_blend_weight=0.0,
        routing_sharpen=1.4,
        version="2.1.0",
        out=out_dir,
    )
    export.run(args)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["shared_qwen_base"] == "qwen_base.pt"
    assert (out_dir / "qwen_base.pt").is_file()

    with S2AFFV2.from_pretrained(out_dir, preset="accurate", cuda_graphs=False, device="cpu") as model:
        assert model._pipeline is not None
        r0, r1 = model._pipeline.qwen[0].reader, model._pipeline.qwen[1].reader
        # Frozen base tensors share exact memory pointers!
        assert r0.encoder.embed_tokens.weight.data_ptr() == r1.encoder.embed_tokens.weight.data_ptr()
        assert (
            r0.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr()
            == r1.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr()
        )
        # Distinct adapters, attention causal flags, final norms, and heads!
        assert r0.bidir is True and r1.bidir is False
        assert r0.encoder.layers[0].self_attn.is_causal is False
        assert r1.encoder.layers[0].self_attn.is_causal is True
        assert r0.encoder.layers[0].self_attn.q_proj.rank == 8
        assert r1.encoder.layers[0].self_attn.q_proj.rank == 4
        assert r0.encoder.layers[0].self_attn.q_proj._folded_scale is True
        assert r0.encoder.norm.weight.data_ptr() != r1.encoder.norm.weight.data_ptr()
        assert r0.head.weight.data_ptr() != r1.head.weight.data_ptr()
        res = model.predict(TEXTS[0])
        assert res.preset == "accurate"

    # Balanced preset loads only 1 adapter cleanly on the same shared bundle
    with S2AFFV2.from_pretrained(out_dir, preset="balanced", cuda_graphs=False, device="cpu") as bal:
        assert bal.predict(TEXTS[0]).preset == "balanced"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for shared LoRA graph & offload test")
def test_cuda_shared_lora_graphs_and_offload_restore() -> None:
    from s2aff.v2 import _packed, serving

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
    )
    enc = Qwen3Model(cfg)
    reader = Reader(enc, 64, pad=0)
    reader.bidir = True
    for layer in reader.encoder.layers:
        layer.self_attn.is_causal = False
    adapters.apply(reader, rank=8, alpha=16, dropout=0.0)
    for mod in reader.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.01)
            mod.fold_scale()
    reader.eval()

    class _DummyBuilder:
        model = QWEN
        pad = 0

    scorer = Scorer(reader, _DummyBuilder(), "cuda", fp16=True, budget=1024, size=8)  # type: ignore[arg-type]
    # Eval-mode LoRALinear with dropout=0.0 must be accepted for CUDA graph capture!
    graphs = serving._for_stage(scorer)
    assert graphs is not None
    graphs.close()

    # Verify PackedIndex offload_projections & restore_projections move fp32 masters off/on GPU cleanly
    enc_fp32 = Qwen3Model(cfg).cuda().eval()
    dummy = object.__new__(_packed.PackedIndex)
    dummy.encoder = enc_fp32
    dummy.device = torch.device("cuda", torch.cuda.current_device())
    dummy._offloaded = []
    moved = dummy.offload_projections()
    assert moved == 14  # 2 layers * 7 projections
    assert enc_fp32.layers[0].self_attn.q_proj.weight.device.type == "cpu"
    assert enc_fp32.embed_tokens.weight.is_cuda
    dummy.restore_projections()
    assert enc_fp32.layers[0].self_attn.q_proj.weight.is_cuda


def test_per_preset_routing_sharpen_and_second_reader_band() -> None:
    c12 = [f"r{i}" for i in range(12)]
    c8 = c12[:8]
    # Both rows route from Stage-1 mmBERT (0.40 in (0.02, 0.98))
    p_fast = [0.40, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    # Row "conf": q1 is confident (0.99, rest 0.001) -> skips q2 under (0.05, 0.95)!
    # Row "unc":  q1 is uncertain (0.45) -> calls q2 and averages!
    q1_rows = {
        "conf": [0.99, 0.001] + [0.001] * 10,
        "unc": [0.45, 0.001] + [0.001] * 10,
    }
    q2_rows = {
        "conf": [0.01, 0.001] + [0.001] * 10,  # would change conf if erroneously called!
        "unc": [0.95, 0.001] + [0.001] * 10,
    }

    class _Retr:
        def search(self, texts, k, *, rr):
            return [c12[:k] for _ in texts]

    class _CountingScorer:
        def __init__(self, rows):
            self._rows = rows
            self.seen: list[str] = []

        def score(self, texts, lists):
            self.seen.extend(texts)
            return [self._rows[t][: len(lst)] for t, lst in zip(texts, lists, strict=True)]

    q1 = _CountingScorer(q1_rows)
    q2 = _CountingScorer(q2_rows)
    pipe = cascade.Cascade(
        _Retr(),
        _CountingScorer({"conf": p_fast, "unc": p_fast}),
        [q1, q2],
        preset="accurate",
        second_reader_band=(0.05, 0.95),
    )
    out_conf, out_unc = pipe.predict(["conf", "unc"])
    assert q1.seen == ["conf", "unc"]
    assert q2.seen == ["unc"]  # confident first-reader row skipped second reader completely!
    assert out_conf.answer == ["r0"]
    assert out_unc.answer == ["r0"]
    assert out_unc.probabilities[0] == pytest.approx(0.70)

    # Exact parity with cascade.offline
    for text, live in (("conf", out_conf), ("unc", out_unc)):
        ref = cascade.offline(
            "accurate",
            cascade.Prediction(c8, p_fast),
            [cascade.Prediction(c12, q1_rows[text]), cascade.Prediction(c12, q2_rows[text])],
            second_reader_band=(0.05, 0.95),
        )
        assert live == ref

    # Invalid second_reader_band bounds rejected cleanly
    for bad_band in ([0.5, 0.5], [0.9, 0.1], [0.0, 0.95], [0.05, 1.0], [0.1]):
        with pytest.raises(ValueError, match="second_reader_band"):
            cascade.validate_second_reader_band(bad_band)


def test_per_preset_routed_blend_weight(tmp_path: Path) -> None:
    from s2aff.v2 import _bundle

    root = tmp_path / "bundle"
    reg = root / "registry"
    reg.mkdir(parents=True)
    for rel in (
        "registry/index.pt",
        "registry/ror_rich.jsonl",
        "retriever.pt",
        "mmbert.pt",
        "qwen.pt",
        "qwen2.pt",
        "models/specter3-base/config.json",
        "models/specter3-base/tokenizer.json",
        "models/mmBERT-base/config.json",
        "models/mmBERT-base/tokenizer.json",
        "models/Qwen3-1.7B-Base/config.json",
        "models/Qwen3-1.7B-Base/tokenizer.json",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode("utf-8"))
    (reg / "manifest.json").write_text(
        json.dumps(
            {
                "ror_version": "v2.17",
                "indexed": 16,
                "checkpoint_sha256": _bundle.digest(root / "retriever.pt"),
                "files": {
                    "index.pt": _bundle.digest(reg / "index.pt"),
                    "ror_rich.jsonl": _bundle.digest(reg / "ror_rich.jsonl"),
                },
            }
        ),
        encoding="utf-8",
    )
    files = {p.relative_to(root).as_posix(): _bundle.digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    manifest = {
        **_bundle.LOCKED,
        "ror_version": "v2.17",
        "temperatures": {"mmbert": 1.0, "qwen": 1.0, "qwen_pair": 1.0},
        "routed_blend_weight": {"balanced": 0.25, "accurate": 0.0},
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert _bundle.verify(root, "fast", manifest_sha256=None, ror_version="v2.17").routed_blend_weight == 0.0
    assert _bundle.verify(root, "balanced", manifest_sha256=None, ror_version="v2.17").routed_blend_weight == 0.25
    assert _bundle.verify(root, "accurate", manifest_sha256=None, ror_version="v2.17").routed_blend_weight == 0.0
    manifest["routed_blend_weight"] = {"fast": 0.1}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="routed_blend_weight"):
        _bundle.verify(root, "balanced", manifest_sha256=None, ror_version="v2.17")


def test_load_shared_merges_single_adapter_and_fp8_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from s2aff.v2 import _packed, serving

    # 1. FP8 availability checks: CPU returns False, S2AFF_QWEN_FP8=0 forces False
    assert _packed.fp8_available(torch.device("cpu")) is False
    monkeypatch.setenv("S2AFF_QWEN_FP8", "0")
    assert _packed.fp8_available(torch.device("cuda")) is False

    # 2. Per-channel FP8 weight quantization produces exact col-major [K, N] + [1, N] fp32 scale
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.float32) * 0.25
    wq_t, sb = _packed._quant_weight_fp8_colwise(w)
    assert wq_t.shape == (64, 32) and wq_t.dtype == torch.float8_e4m3fn
    assert wq_t.stride() == (1, 64)
    assert sb.shape == (1, 32) and sb.dtype == torch.float32
    recon = (wq_t.float() * sb).t()
    assert (recon - w).abs().mean().item() / w.abs().mean().item() < 0.05

    # 3. serving.cuda_graphs cleanly skips dynamic packed stages without .static (e.g. PackedQwen)
    class _FakeDynamicPacked:
        graph = None

    class _FakeStage:
        _graphs = None
        _packed = _FakeDynamicPacked()

    fake = _FakeStage()
    with serving.cuda_graphs(fake):  # type: ignore[arg-type]
        assert fake._packed.graph is None
        assert serving.captured_shapes(fake) == 0  # type: ignore[arg-type]

    # 4. Single-adapter load_shared merges LoRA in-place (zero LoRALinear remaining) and matches unmerged
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        use_cache=False,
    )
    base_dir = tmp_path / "qbase"
    base_dir.mkdir()
    cfg.save_pretrained(base_dir)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<pad>").save_pretrained(base_dir)

    rich = tmp_path / "ror_rich.jsonl"
    rich.write_text(
        json.dumps(
            {
                "id": "https://ror.org/000000001",
                "display": "Alpha Institute",
                "names": ["Alpha Institute"],
                "acronyms": [],
                "city": "Boston",
                "admin1": "MA",
                "cc": "US",
                "types": ["education"],
                "status": "active",
                "parents": [],
                "children": [],
                "related": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    table, card_tokens = qcards.load_table(rich, "qcards-v2.1@96")

    torch.manual_seed(11)
    enc = Qwen3Model(cfg).eval()
    base_pt = tmp_path / "qwen_base.pt"
    torch.save({"config": {"base_config_sha256": digest(base_dir / "config.json")}, "encoder": enc.state_dict()}, base_pt)

    r_ref = Reader(enc, 32, pad=0)
    r_ref.bidir = True
    for layer in r_ref.encoder.layers:
        layer.self_attn.is_causal = False
    adapters.apply(r_ref, rank=4, alpha=8, dropout=0.0)
    for mod in r_ref.modules():
        if isinstance(mod, adapters.LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.05)
    ckpt1 = tmp_path / "q1.pt"
    torch.save(
        {
            "config": {
                "model": QWEN,
                "readout": "card",
                "bidir": True,
                "cards": "qcards-v21",
                "card_tokens": card_tokens,
                "adapter": "lora",
                "adapter_rank": 4,
                "adapter_alpha": 8,
                "adapter_dropout": 0.0,
                "base_config_sha256": digest(base_dir / "config.json"),
            },
            "adapter": adapters.trainable_state(r_ref),
        },
        ckpt1,
    )

    [(r_single, _)] = Reader.load_shared(base_dir, base_pt, table, [ckpt1], "cpu", fp16=False, card_tokens=card_tokens)
    assert not any(isinstance(m, adapters.LoRALinear) for m in r_single.modules())

    [(r_pair0, _), (r_pair1, _)] = Reader.load_shared(
        base_dir, base_pt, table, [ckpt1, ckpt1], "cpu", fp16=False, card_tokens=card_tokens
    )
    assert any(isinstance(m, adapters.LoRALinear) for m in r_pair0.modules())
    assert r_pair0.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr() == (
        r_pair1.encoder.layers[0].self_attn.q_proj.base.weight.data_ptr()
    )

    from s2aff.v2.reader import _Tensors

    ids = torch.tensor([[2, 3, 2, 0]])
    mask = torch.tensor([[True, True, True, False]])
    pos = torch.tensor([0, 1, 2])
    with torch.no_grad():
        y_single = r_single._run(_Tensors(ids, mask, pos, True))
        y_pair = r_pair0._run(_Tensors(ids, mask, pos, True))
    assert (y_single - y_pair).abs().max().item() < 1e-5
