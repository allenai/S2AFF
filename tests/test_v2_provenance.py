"""A fail-closed boundary for teacher labels, raw text, paper IDs and H1 weights."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from s2aff.v2.data import load_clean, raw_strings, validate
from s2aff.v2.io import digest, rows, write_rows
from s2aff.v2.prepare import prepare
from s2aff.v2.provenance import Holdouts


def gold():
    return {
        "id": "T000001",
        "string": "A",
        "required": ["x"],
        "optional": [],
        "former": [],
        "candidates": [str(i) for i in range(24)],
        "_source": "train_prod",
    }


@pytest.mark.parametrize("source", ["set_point", "setpoint", "t3_silver", "t4_silver", "t3_unlabeled"])
def test_block_label_fields_and_sources(tmp_path, source):
    for record in [
        dict(gold(), _source=source),
        {**gold(), source: ["x"]},
        dict(gold(), answers={source: ["x"]}),
        dict(gold(), required=[{"source": source}]),
    ]:
        path = tmp_path / "v2_clean_gold.jsonl"
        write_rows(path, [record])
        meta = {
            "set_point_labels_used": 0,
            "overlaps_after": 0,
            "files": {path.name: {"sha256": digest(path), "rows": 1}},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError):
            load_clean(path)
    with pytest.raises(ValueError):
        validate([dict(gold(), _source="t3_unlabeled")], unlabeled=True)


def test_block_invalid_synthetic_or_weights_and_tampering(tmp_path):
    with pytest.raises(ValueError, match="synthetic"):
        validate([dict(gold(), id="synth|empty|0", _source="synth_former")])
    for h in [None, 0, True, float("nan")]:
        with pytest.raises(ValueError, match="H1"):
            validate([dict(gold(), _source="s2gap_target", _sample_weight=h)])
    with pytest.raises(ValueError, match="duplicate"):
        validate([gold(), gold()])
    path = tmp_path / "gold.jsonl"
    write_rows(path, [gold()])
    meta = {
        "set_point_labels_used": 0,
        "overlaps_after": 0,
        "files": {path.name: {"sha256": digest(path), "rows": 1}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    assert load_clean(path) == [gold()]
    write_rows(path, [dict(gold(), string="changed")])
    with pytest.raises(ValueError, match="modified"):
        load_clean(path)


def test_text_projection_never_decodes_labels(tmp_path):
    path = tmp_path / "t3_silver.jsonl"
    # The suffix is deliberately undecodable, so parsing the entire object would fail.
    path.write_text('{"id":"T000001","string":"a\\"b","required":malformed}\n')
    assert list(raw_strings(path)) == [{"id": "T000001", "string": 'a"b', "_source": "t3_unlabeled"}]
    with pytest.raises(ValueError, match="Set-point"):
        load_clean(path)
    path.write_text('{"id":"T000001","required":["x"],"string":"a"}\n')
    with pytest.raises(ValueError, match="prefix"):
        list(raw_strings(path))


def test_hash_only_and_all_paper_occurrences(tmp_path):
    occ = [
        {"string_id": "T000001", "paper": 5},
        {"string_id": "T000001", "paper": 6},
        {"string_id": "T000002", "paper": 6},
    ]
    guard = Holdouts(occ)
    guard.add("prod_dev", [{"id": "T000002", "string": "Dev only"}], 1)
    path = tmp_path / "all_inputs.jsonl"
    write_rows(path, [{"id": "prod1021:7:1:0", "string": "Holdout 123, City"}])
    with pytest.raises(ValueError, match="Blind"):
        list(rows(path))
    with pytest.raises(ValueError, match="Blind"):
        digest(path)
    with pytest.raises(ValueError, match="duplicate holdout"):
        Holdouts(occ).add("prod_dev", [gold(), gold()], 1)
    guard.add_sealed(path, expected=1)
    followup = tmp_path / "followup_inputs.jsonl"
    write_rows(followup, [{"id": "prod1021:99:0:1", "string": "Followup Only Inst"}])
    guard.add_followup(followup, expected=1)
    data = [
        gold(),
        dict(gold(), id="s2orc1212:7:0", string="Different"),
        dict(gold(), id="r1", string="Holdout 123, City"),
        dict(gold(), id="r2", string="Holdout 456 City"),
        dict(gold(), id="r3", string="dev ONLY."),
        dict(gold(), id="r4", string="DevOnly"),
        dict(gold(), id="r5", string="Followup Only Inst"),
        dict(gold(), id="prod1021:99:2:0", string="Same Followup Paper"),
        dict(gold(), id="ok", string="Independent"),
    ]
    kept, report = guard.filter(data)
    assert [r["id"] for r in kept] == ["ok"]
    assert report["paper_rows"] == 3
    assert report["reasons"]["s2_test_sealed.raw"] == 1
    assert report["reasons"]["s2_test_sealed.loose_key"] == 2
    assert report["reasons"]["s2_followup_sealed.raw"] == 1
    assert report["reasons"]["s2_followup_sealed.paper_id"] == 1
    assert report["reasons"]["prod_dev.key"] == 1
    assert report["reasons"]["prod_dev.fold_v2"] == 2
    assert all(len(value) == 32 for _, value in guard.index)
    assert "Holdout" not in repr(guard.index)
    with pytest.raises(ValueError, match="paper"):
        guard.filter([dict(gold(), id="T123456")])


@pytest.mark.integration
def test_all_splits_zero_overlap(tmp_path):
    if not os.getenv("S2AFF_BENCH"):
        pytest.skip("Set S2AFF_BENCH for the pinned intake audit")
    out = tmp_path / "clean"
    report = prepare(Path(os.environ["S2AFF_BENCH"]), out)
    assert report["holdouts"] == {
        "old_test": 54616,
        "t2_dev": 3278,
        "prod_dev": 3000,
        "s2_gap_dev": 1817,
        "validation": 2271,
        "s2_test_sealed": 29000,
    }
    assert report["set_point_labels_used"] == report["overlaps_after"] == 0
    assert report["H1"]["weighted"] == 4854
    assert report["H1"]["sum"] == pytest.approx(4854)
    assert report["H1"]["effective_rows"] == pytest.approx(1949.984475)
    assert (report["H1"]["pdf_positive"], report["H1"]["non_latin_positive"]) == (2188, 1194)
    for name, intake, paper, retained in [
        ("v2_clean_gold", 53952, 17, 53918),
        ("v2_unlabeled_prod", 30000, 24, 29966),
    ]:
        metrics = report[name]
        assert metrics["after_paper_exclusion"] == intake - paper
        assert metrics["other_exclusions"] == intake - paper - retained
        assert (metrics["intake"], metrics["paper_rows"], metrics["kept"]) == (intake, paper, retained)
        actual = load_clean(out / f"{name}.jsonl", unlabeled=name == "v2_unlabeled_prod")
        assert len(actual) == retained
        assert not any(r["id"] == "T041070" for r in actual)
