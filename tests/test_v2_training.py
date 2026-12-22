"""Small, offline optimization steps, checkpoint round trips and hard-label safeguards."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import transformers
from s2aff.v2 import SEED, h2, pseudo, qcards, serving, train_reader, train_retriever, training
from s2aff.v2._batching import fixed_batches
from s2aff.v2.cascade import Prediction
from s2aff.v2.data import load_clean, training_data
from s2aff.v2.io import digest, rows, write_rows
from s2aff.v2.provenance import COUNTS, SEALED
from s2aff.v2.reader import MMBERT, QWEN, Inputs, ListInput, Reader, Scorer, sample_ids, steps
from s2aff.v2.retriever import Index, Retriever, row_fold
from s2aff.v2.ror_rich import build
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

IDS = [f"r{i}" for i in range(24)]


def test_normalization_across_microbatches():
    a = ListInput(0, [1, 2, 3], [0, 1, 2], [1, 0, 0], [1, 0, 2], 3.0)
    b = ListInput(1, [1, 2], [0, 1], [1, 0], [1, 1])
    assert list(steps([[a, b, a], [b, b]], 2)) == [[[a, b]], [[a], [b]], [[b]]]
    for norm, denom, expected in (
        ("lists", 4, [-1, 0, 2, -0.5, 0.5]),
        ("candidates", 11, [-3, 0, 6, -1, 1]),
    ):
        x = torch.zeros(5, requires_grad=True)
        assert train_reader.denominator([[a], [b]], norm) == denom
        total = train_reader.loss_sum(x[:3], [a], norm) + train_reader.loss_sum(x[3:], [b], norm)
        assert total.item() / denom == pytest.approx(math.log(2))
        assert torch.allclose(total, train_reader.loss_sum(x, [a, b], norm))
        total.backward()
        torch.testing.assert_close(x.grad, torch.tensor(expected).float() * 0.5)
    assert training.schedule(1.0, 0, 100) == pytest.approx(1 / 6)
    assert training.schedule(1.0, 6, 100) == 1
    assert training.schedule(1.0, 99, 100) == pytest.approx(1 / 94)


def test_held_filter_negatives_and_multi_positive_loss():
    a = {
        "string": "!",
        "_source": "train_prod",
        "required": ["a", "b"],
        "optional": ["c"],
        "candidates": ["a", "b", "c", "withdrawn", "d", "d"],
    }
    data = [a, dict(a, string="NORTH-Clinic"), dict(a, required=[]), dict(a, _source="synth_former")]
    assert train_retriever.select(data, ["", "North Clinic"]) == [a]
    assert train_retriever.select([a], [], row_fold(a)) == []
    assert train_retriever.select([a], [], 1 - row_fold(a)) == [a]
    assert train_retriever.sample_cards([a], {"a", "b", "c", "d"}, random.Random(0)) == ["a", "b", "d"]
    with pytest.raises(ValueError, match="withdrawn"):
        train_retriever.sample_cards([a], {"a"}, random.Random(0))
    logits = torch.tensor([[1.0, 2.0, 99.0, 0.0]], requires_grad=True)
    loss = train_retriever.info_nce(logits, [a], list("abcd"), 1.0)
    assert loss.item() == pytest.approx((math.log1p(math.exp(-1)) + math.log1p(math.exp(-2))) / 2)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[0, 2] == 0
    assert logits.grad[0, 3] > 0


def test_agreement_confidence_and_ancestors():
    r = {"id": "unlabeled", "string": "North", "candidates": IDS}
    ancestors = {"r0": ["r1", "r2"], "r1": ["r2", "r3"]}
    p = Prediction(IDS, [0.99, 0.99] + [0.01] * 22)
    out = pseudo.label(r, p, p, ancestors)
    assert out is not None
    assert out["required"] == ["r0", "r1"]
    assert out["optional"] == ["r2", "r3"]
    assert "probabilities" not in out
    empty = Prediction(IDS, [0.01] * 24)
    blank = pseudo.label(r, empty, empty, {})
    assert blank is not None and blank["required"] == []
    assert pseudo.label(r, p, empty, ancestors) is None
    for boundary in (0.02, 0.98):
        q = Prediction(IDS, [boundary] + [0.01] * 23)
        assert pseudo.label(r, q, q, ancestors) is None
    with pytest.raises(ValueError, match="align"):
        pseudo.label(r, p, Prediction(IDS[::-1], p.probabilities), ancestors)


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


@pytest.fixture
def tiny(tmp_path):
    """Produce two certified inputs with non-overlapping IDs and a real miniature ROR release."""
    root = tmp_path
    snapshot(root / QWEN, QWEN)
    records = [
        {
            "id": rid,
            "status": "active",
            "names": [{"value": "North University " + rid, "types": ["ror_display"]}],
            "locations": [],
            "relationships": [],
        }
        for rid in IDS
    ]
    records[0]["relationships"] = [{"id": "r1", "type": "parent"}]
    build(records, {}, root)
    base = {"string": "North University", "candidates": IDS, "required": ["r0"], "optional": ["r1"], "former": []}
    gold = [
        dict(base, id="g", _source="train_prod"),
        dict(base, id="s", _source="s2gap_pilot", _sample_weight=3.0, string="City University"),
    ]
    unlabeled = [{"id": "u", "_source": "t3_unlabeled", "string": "South University"}]
    manifest = {"set_point_labels_used": 0, "overlaps_after": 0, "files": {}}
    for name, dataset in [("gold", gold), ("raw", unlabeled)]:
        path = root / f"{name}.jsonl"
        write_rows(path, dataset)
        manifest["files"][path.name] = {"rows": len(dataset), "sha256": digest(path)}
        write_rows(root / f"{name}.lists", ({"id": r["id"], "candidates": IDS} for r in dataset))
    (root / "manifest.json").write_text(json.dumps(manifest))
    return argparse.Namespace(
        model=QWEN,
        base=root / QWEN,
        rich=root / "ror_rich.jsonl",
        meta=root / "ror_meta.jsonl",
        lists=root / "gold.lists",
        gold=root / "gold.jsonl",
        pseudo=None,
        arm="teacher",
        seed=SEED,
        bce_norm="lists",
        device="cpu",
        smoke=None,
        clean_provenance=True,
        out=root / "q1",
    )


@pytest.mark.parametrize("name", [QWEN, MMBERT])
def test_fixed_scoring_preserves_positions_and_decisions(tiny, tmp_path, name):
    if name == MMBERT:
        snapshot(tmp_path / name, name)
    model, builder = Reader.load(name, tmp_path / name, qcards.Table(tiny.rich))
    budget, size = (1024, 8) if name == QWEN else (4096, 16)
    scorer = Scorer(model, builder, "cpu", fp16=False, budget=budget, size=size)
    texts = ["North University"] * 9 + ["South University", "City " * 80, "North University"]
    lists = [IDS[:8]] * 9 + [IDS[:12], IDS[:8], IDS[:8]]
    expected = scorer.score(texts, lists)
    with patch("torch.cuda.Stream", side_effect=AssertionError), serving.cuda_graphs(scorer):
        assert scorer._graphs is None
        assert scorer.score(texts, lists) == expected
    scorer._fixed_shapes = True
    scores = scorer.score(texts, lists)
    for i in (0, 8, 9, 10, 11):
        assert scores[i] == scorer.score([texts[i]], [lists[i]])[0]
    assert [len(x) for x in scores] == [len(ids) for ids in lists]
    assert all(x == pytest.approx(y, abs=1e-5) for x, y in zip(scores, expected, strict=True))
    assert scores == scorer.score(texts[::-1], lists[::-1])[::-1]


@pytest.mark.parametrize(
    ("allowed", "multiple", "budget", "size"),
    [(serving._QUERIES, 32, 2048, 64), (serving._MMBERT, 64, 4096, 16), (serving._QWEN, 64, 1024, 8)],
)
def test_capture_budget_matches_serving_buckets(allowed, multiple, budget, size):
    lengths = [(i * multiple - 1, 1) for i in range(1, 17)]
    buckets = fixed_batches(lengths, multiple=multiple, budget=budget, size=size)
    assert len(allowed) == 16
    assert allowed == {(height, width) for _, height, width in buckets}


@pytest.mark.skipif(transformers.__version__ != "4.57.6", reason="Version-specific SDPA mask contract")
@pytest.mark.parametrize("name", [MMBERT, QWEN])
@torch.inference_mode()
def test_graph_masks_match_transformers(tiny, tmp_path, name):
    if name == MMBERT:
        snapshot(tmp_path / name, name)
    model, _ = Reader.load(name, tmp_path / name, qcards.Table(tiny.rich))
    encoder = model.eval().encoder
    ids = torch.randint(1, 8, (3, 192))
    mask = torch.arange(192) < torch.tensor([17, 101, 191])[:, None]
    if isinstance(encoder, ModernBertModel):
        full, local = serving._modern_masks(mask, encoder.dtype, encoder.config.local_attention)
        reference = encoder._update_attention_mask(mask, output_attentions=False)
        assert torch.equal(full, reference[0]) and torch.equal(local, reference[1])
        assert not torch.equal(full, local)
    else:
        assert isinstance(encoder, Qwen3Model)
    eager = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    assert torch.equal(serving._fixed_hidden(encoder, ids, mask), eager)


@pytest.mark.skipif(not torch.cuda.is_available() or transformers.__version__ != "4.57.6", reason="CUDA graph stack")
@pytest.mark.parametrize("name", [MMBERT, QWEN])
@torch.inference_mode()
def test_cuda_reader_replays_private_buffers_and_falls_back(tiny, tmp_path, name):
    if name == MMBERT:
        snapshot(tmp_path / name, name)
    model, builder = Reader.load(name, tmp_path / name, qcards.Table(tiny.rich))
    budget, size, k = (1024, 8, 12) if name == QWEN else (4096, 16, 8)
    scorer = Scorer(model, builder, "cuda", budget=budget, size=size)
    texts = ["North", "City South", "University City " * 50, "North"]
    lists = [IDS[:k], IDS[2 : k + 2], IDS[3 : k + 3], IDS[:k]]
    expected = scorer.score(texts, lists)
    overflow = ["South " * 1100]
    long_expected = scorer.score(overflow, lists[:1])
    # The full 1024-token case must take the causal all-valid eager kernel.
    full = [ListInput(0, [4] * 1024, [1023], [1], [1])]
    full_expected = model._logits(full, 1024)
    with serving.cuda_graphs(scorer):
        cache = scorer._graphs
        assert cache is not None
        assert torch.equal(model._logits(full, 1024, cache), full_expected)
        assert scorer.score(overflow, lists[:1]) == long_expected and not cache._cache
        assert scorer.score(texts, lists) == expected
        assert cache._cache and all(entry is not None for entry in cache._cache.values())
        assert scorer.score(texts[::-1], lists[::-1]) == expected[::-1]
        assert [scorer.score([s], [c])[0] for s, c in zip(texts, lists, strict=True)] == expected
        assert cache._cache.keys() <= (serving._QWEN if name == QWEN else serving._MMBERT)
        shape, entry = next(iter(cache._cache.items()))
        assert entry is not None
        replayed = cache.replay(model.encoder, entry.ids.clone(), entry.mask.clone())
        assert replayed is not None and replayed.data_ptr() != entry.output.data_ptr()
        saved = replayed.clone()
        changed = cache.replay(model.encoder, torch.ones_like(entry.ids), entry.mask.clone())
        assert changed is not None and not torch.equal(changed, saved)
        assert torch.equal(replayed, saved)
        assert cache.replay(model.encoder, entry.ids[:1, :17], entry.mask[:1, :17]) is None
        assert cache._cache[shape] is entry
    assert scorer._graphs is None and cache._closed and not cache._cache
    assert scorer.score(texts, lists) == expected


def test_clean_trainer_boundaries(tiny):
    tiny.clean_provenance = False
    with pytest.raises(ValueError, match="provenance"):
        train_reader.train(tiny)
    tiny.clean_provenance = True
    with pytest.raises(ValueError, match="pseudo"):
        train_retriever.train(tiny)
    tiny.arm = "clean_no_s2"
    with pytest.raises(ValueError, match="pseudo"):
        train_reader.train(tiny)
    assert not tiny.out.exists()


def test_h2_rejects_cross_arm_rows_and_unretrieved_knowledge(tiny):
    row = dict(next(rows(tiny.gold)), _source="s2gap_knowledge", _sample_weight=1.0)
    with pytest.raises(ValueError, match="Arm 2"):
        h2._check_row(row, None, h2.ARMS[0])
    with pytest.raises(ValueError, match="unretrieved"):
        h2._check_row(dict(row, required=["missing"]), None, h2.ARMS[1])
    with pytest.raises(ValueError, match="empty"):
        h2._check_row(dict(row, _source="s2gap_context_empty"), None, h2.ARMS[1])
    with pytest.raises(ValueError, match="overlaps"):
        h2._check_row(row, row, h2.ARMS[1])
    tiny.arm = h2.ARMS[0]
    tiny.pseudo = tiny.gold
    with pytest.raises(ValueError, match="--h2"):
        train_reader.train(tiny)
    tiny.h2 = tiny.gold
    with pytest.raises(ValueError, match="normalization"):
        train_reader.train(tiny)
    assert not tiny.out.exists()


@pytest.mark.parametrize("arm,model", [(h2.ARMS[0], QWEN), (h2.ARMS[1], QWEN), (h2.ARMS[1], MMBERT)])
def test_h2_balanced_round_trip_and_guard(tiny, tmp_path, arm, model):
    root = tmp_path / "balanced"
    root.mkdir()
    gold = load_clean(tiny.gold)
    weighted = dict(gold[1], _sample_weight=1.2)
    target = dict(weighted, id="t", _source="s2gap_target")
    write_rows(tiny.gold, [*gold, target])
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    manifest["files"][tiny.gold.name] = {"sha256": digest(tiny.gold), "rows": 3}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    pseudo_row = dict(gold[0], id="u", string="South University", _source="pseudo_clean")
    tiny.pseudo = root / "pseudo.jsonl"
    write_rows(tiny.pseudo, [pseudo_row])
    teachers = {
        "gold_sha256": digest(tiny.gold),
        "unlabeled_sha256": digest(tmp_path / "raw.jsonl"),
        "teachers": ["a", "b"],
        "set_point_labels_used": 0,
        "overlaps_after": 0,
        "files": {tiny.pseudo.name: {"rows": 1, "sha256": digest(tiny.pseudo)}},
    }
    (root / "manifest.json").write_text(json.dumps(teachers))
    missed = dict(pseudo_row, candidates=[*IDS[1:], "extra"])
    cohort = [gold[0], weighted, target, dict(weighted, id="b", _source="s2gap_balance"), missed]
    if arm == h2.ARMS[1]:
        cohort.append(dict(weighted, id="c", _source="s2gap_context_empty", _sample_weight=1.0, required=[]))
        cohort.append(dict(weighted, id="k", _source="s2gap_knowledge", _sample_weight=1.0))
    tiny.arm, tiny.h2, tiny.lists = arm, root / f"{arm}.jsonl", root / "h2.lists"
    write_rows(tiny.h2, cohort)
    write_rows(tiny.lists, ({"id": r["id"], "candidates": r["candidates"]} for r in cohort))
    (root / "provenance.json").write_text("{}")
    meta = {
        "rows": len(cohort),
        "sha256": digest(tiny.h2),
        "lists_sha256": digest(tiny.lists),
        "overlap": {"excluded": 0},
        "sources": Counter(r["_source"] for r in cohort),
    }
    guard = {
        "arms": {arm: meta},
        "holdouts": {**COUNTS, SEALED: 29000, "s2_gap_full": 1945},
        "set_point_labels_used": 0,
        "silver_label_fields_read_into_outputs": 0,
        "overlaps_after": 0,
        "gold_sha256": digest(tiny.gold),
        "pseudo_sha256": digest(tiny.pseudo),
        "provenance_sha256": digest(root / "provenance.json"),
        "extra_lists_applied": True,
        "extra_lists_sha256": "a" * 64,
        "crossfit_sha256": "b" * 64,
    }
    gpath = root / "guard.json"
    gpath.write_text(json.dumps(guard))
    args = (tiny.h2, arm, tiny.gold, tiny.pseudo, tiny.lists)
    verified = h2.load(*args)
    assert verified == cohort and verified[1]["_sample_weight"] == 1.2
    assert "r0" in sample_ids(verified[4], random.Random(0)) and "r0" not in verified[4]["candidates"]
    if model == MMBERT:
        tiny.base = tmp_path / MMBERT
        tiny.model = model
        snapshot(tiny.base, model)
    else:
        tiny.bce_norm = "candidates"
    # Use valid registry candidates for the actual optimizer smoke.
    cohort[4] = pseudo_row
    write_rows(tiny.h2, cohort)
    meta["sha256"] = digest(tiny.h2)
    gpath.write_text(json.dumps(guard))
    with pytest.raises(ValueError, match="order"):
        h2.load(*args)
    write_rows(tiny.lists, ({"id": r["id"], "candidates": r["candidates"]} for r in cohort))
    meta["lists_sha256"] = digest(tiny.lists)
    gpath.write_text(json.dumps(guard))
    train_reader.train(tiny)
    config = json.loads((tiny.out / "run.json").read_bytes())["config"]
    assert config["h2_sha256"] == digest(tiny.h2) and config["guard_sha256"] == digest(gpath)
    gpath.write_text(json.dumps(dict(guard, extra_lists_applied=False)))
    with pytest.raises(ValueError, match="provenance"):
        h2.load(*args)
    gpath.write_text(json.dumps(guard))
    write_rows(tiny.lists, [])
    with pytest.raises(ValueError, match="provenance"):
        h2.load(*args)
    with pytest.raises(ValueError, match="teacher labels"):
        h2._check_row(dict(pseudo_row, required=[]), pseudo_row, arm)


def test_training_and_generation_round_trip(tiny, tmp_path, monkeypatch):
    args = tiny
    table = qcards.Table(args.rich)
    teachers = []
    for i in range(2):
        args.seed = SEED + i
        args.out = tmp_path / f"reader{i}"
        train_reader.train(args)
        path = args.out / "reader.adapter.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert set(state) == {"config", "step", "adapter"} and state["step"] == 3
        assert state["config"]["lr"] == 1e-4
        assert (args.out / (path.name + ".sha256")).read_text().split()[0] == digest(path)
        assert [(r["epoch"], r["rows"]) for r in rows(args.out / "train.jsonl")] == [(1, 2), (2, 2), (3, 2)]
        teachers.append(path)
    data = load_clean(args.gold)
    scores = pseudo.score_teacher(teachers[0], args.base, table, data, "cpu")
    assert len(scores) == 2 and all(len(p.candidates) == 24 for p in scores)
    with pytest.raises(ValueError, match="independent"):
        pseudo.check_teachers([teachers[0]] * 2, digest(args.gold), digest(args.rich))
    with pytest.raises(ValueError, match="Uncertified"):
        pseudo.check_teachers(teachers, "wrong", digest(args.rich))
    # Tiny random backbones have no useful margin. Inject only the teacher probabilities.
    monkeypatch.setattr(pseudo, "score_teacher", lambda *a: [Prediction(IDS, [0.99] + [0.01] * 23)])
    args.unlabeled = tmp_path / "raw.jsonl"
    args.lists = tmp_path / "raw.lists"
    args.teachers = teachers
    args.out = tmp_path / "pseudo"
    report = pseudo.generate(args)
    assert report["retention"] == 1 and report["empty_rate"] == 0 and report["with_optional"] == 1
    args.pseudo = args.out / "pseudo_clean_30k.jsonl"
    assert [r["id"] for r in training_data(args.gold, args.pseudo, include_s2=False)] == ["g", "u"]
    all_data = training_data(args.gold, args.pseudo)
    assert len(all_data) == 3
    args.lists = tmp_path / "all.lists"
    write_rows(args.lists, ({"id": r["id"], "candidates": IDS} for r in all_data))
    args.model = MMBERT
    args.base = tmp_path / MMBERT
    snapshot(args.base, MMBERT)
    args.arm = "clean_h1_s2"
    args.out = tmp_path / "mm"
    train_reader.train(args)
    model, builder = Reader.load(MMBERT, args.base, table, args.out / "model.weights.pt")
    sample = Inputs(builder, all_data)
    assert sample.pack(1).sample_weight == 3
    assert sample.pack(0).weights[:2] == [1, 0]
    assert len(Scorer(model, builder, "cpu", fp16=False).score(["North"], [IDS[:8]])[0]) == 8

    args.base = tmp_path / QWEN
    args.passages = tmp_path / "passages.jsonl"
    args.gap_lists = tmp_path / "gap.lists"
    write_rows(args.gap_lists, [{"id": "s", "candidates": IDS}])
    args.fold_key = "v2"
    args.held = []
    args.holdout = None
    args.out = tmp_path / "retr"
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        train_retriever.train(args)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    ckpt = args.out / "model.weights.pt"
    assert set(torch.load(ckpt, weights_only=True, map_location="cpu")) == {"config", "step", "model"}
    retriever, tok = Retriever.load(args.base, ckpt)
    index = Index.build(retriever, tok, args.passages)
    assert set(index.search(["University"], 24)[0]) == set(IDS)

    # A correct digest on a pseudo file cannot override the audited ID + string cohort.
    manifest = args.pseudo.parent / "manifest.json"
    write_rows(args.pseudo, [dict(all_data[-1], string="different")])
    report["files"][args.pseudo.name]["sha256"] = digest(args.pseudo)
    manifest.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="outside the audited"):
        training_data(args.gold, args.pseudo)
