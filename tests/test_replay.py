import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "replay_gold_subset.jsonl"

_spec = importlib.util.spec_from_file_location("replay", ROOT / "scripts" / "replay.py")
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)


def _rec(text, cands=("https://ror.org/a", "https://ror.org/b"), scores=(0.9, 0.1), main=("Main",), **extra):
    return {
        "raw_affiliation": text,
        "main_from_ner": list(main),
        "child_from_ner": [],
        "address_from_ner": [],
        "stage2_candidates": list(cands),
        "stage2_scores": list(scores),
        **extra,
    }


def test_identical_runs_pass_regardless_of_order():
    left = [_rec("x"), _rec("y", cands=("NO_ROR_FOUND",), scores=(0.0,))]
    right = list(reversed(left))
    report = replay.diff_records(left, right)
    assert report["passed"]
    assert report["identical"] == 2
    assert report["differences"] == {}


def test_score_within_tolerance_passes_and_beyond_fails():
    assert replay.diff_records([_rec("x", scores=(0.9, 0.1))], [_rec("x", scores=(0.9 + 5e-7, 0.1))])["passed"]
    report = replay.diff_records([_rec("x", scores=(0.9, 0.1))], [_rec("x", scores=(0.9 + 1e-5, 0.1))])
    assert not report["passed"]
    assert report["differences"] == {"stage2_scores": 1, "top_score": 1}
    assert report["same_top_id"] == 1


@pytest.mark.parametrize(
    "left_cands,right_cands,kind",
    [
        (("https://ror.org/a",), ("https://ror.org/b",), "top_id:different_org"),
        (("https://ror.org/a",), ("NO_ROR_FOUND",), "top_id:match_to_no_match"),
        (("NO_CANDIDATES_FOUND",), ("https://ror.org/a",), "top_id:no_match_to_match"),
        (("NO_CANDIDATES_FOUND",), ("NO_ROR_FOUND",), "top_id:no_match_kind"),
    ],
)
def test_top_id_flip_kinds(left_cands, right_cands, kind):
    report = replay.diff_records([_rec("x", cands=left_cands, scores=(0.5,))], [_rec("x", cands=right_cands, scores=(0.5,))])
    assert kind in report["differences"]
    assert report["same_top_id"] == 0
    assert not report["passed"]


def test_swapped_tie_at_top_is_labelled_tie_order():
    left = _rec("x", cands=("https://ror.org/a", "https://ror.org/b"), scores=(0.55, 0.55))
    right = _rec("x", cands=("https://ror.org/b", "https://ror.org/a"), scores=(0.55, 0.55))
    report = replay.diff_records([left], [right])
    assert report["differences"] == {"top_id:tie_order": 1}
    assert not report["passed"]


def test_swap_without_tie_within_run_is_different_org():
    left = _rec("x", cands=("https://ror.org/a", "https://ror.org/b"), scores=(0.9, 0.5))
    right = _rec("x", cands=("https://ror.org/b", "https://ror.org/a"), scores=(0.9, 0.5))
    report = replay.diff_records([left], [right])
    assert report["differences"] == {"top_id:different_org": 1}
    assert not report["passed"]


@pytest.mark.parametrize(
    "left_scores,right_scores",
    [((0.55, 0.55), (0.55, 0.30)), ((0.55, 0.30), (0.55, 0.55)), ((0.55, 0.55), (0.60, 0.60))],
    ids=["tied_left_only", "tied_right_only", "tied_both_different_top_score"],
)
def test_swap_without_tie_on_both_sides_at_same_score_is_different_org(left_scores, right_scores):
    left = _rec("x", cands=("https://ror.org/a", "https://ror.org/b"), scores=left_scores)
    right = _rec("x", cands=("https://ror.org/b", "https://ror.org/a"), scores=right_scores)
    report = replay.diff_records([left], [right])
    assert report["differences"] == {"top_id:different_org": 1}


def test_lower_rank_order_and_ner_fields_are_checked():
    left = _rec("x", cands=("https://ror.org/a", "https://ror.org/b", "https://ror.org/c"), scores=(0.9, 0.2, 0.2))
    right = _rec("x", cands=("https://ror.org/a", "https://ror.org/c", "https://ror.org/b"), scores=(0.9, 0.2, 0.2), main=("Other",))
    report = replay.diff_records([left], [right])
    assert report["differences"] == {"main_from_ner": 1, "stage2_candidates": 1}
    assert report["same_top_id"] == 1


def test_ner_order_only_is_reported_but_fails_only_when_strict():
    left = [_rec("x", main=("Wuhan", "China"))]
    right = [_rec("x", main=("China", "Wuhan"))]
    report = replay.diff_records(left, right)
    assert report["differences"] == {"main_from_ner:order_only": 1}
    assert report["identical"] == 0
    assert report["passed"]
    assert not replay.diff_records(left, right, strict_ner_order=True)["passed"]


@pytest.mark.parametrize("left,right", [((0.9, 0.1), (float("nan"), 0.1)), ((0.9, 0.1), (0.9, float("nan")))])
def test_nan_on_one_side_fails(left, right):
    report = replay.diff_records([_rec("x", scores=left)], [_rec("x", scores=right)])
    assert not report["passed"]
    assert "stage2_scores" in report["differences"]


def test_nan_on_both_sides_passes():
    nan = float("nan")
    assert replay.diff_records([_rec("x", scores=(nan, 0.1))], [_rec("x", scores=(nan, 0.1))])["passed"]


def test_display_name_change_fails():
    report = replay.diff_records([_rec("x", top_candidate_display_name="A")], [_rec("x", top_candidate_display_name="B")])
    assert report["differences"] == {"top_candidate_display_name": 1}
    assert not report["passed"]


def test_ror_version_change_fails():
    report = replay.diff_records([_rec("x", ror_version="v2.15-2026-10-20")], [_rec("x", ror_version="v2.16-2026-12-01")])
    assert report["differences"] == {"ror_version": 1}
    assert not report["passed"]


def test_ror_version_missing_on_one_side_is_not_compared():
    report = replay.diff_records([_rec("x", ror_version=None)], [_rec("x", ror_version="v2.15-2026-10-20")])
    assert report["passed"]
    assert "ror_version" not in report["compared_fields"]


def test_ror_version_present_on_both_sides_is_listed_as_compared():
    report = replay.diff_records([_rec("x", ror_version="custom")], [_rec("x", ror_version="custom")])
    assert report["passed"]
    assert "ror_version" in report["compared_fields"]


def test_ner_none_against_empty_list_fails():
    left = _rec("x")
    right = dict(_rec("x"), child_from_ner=None)
    report = replay.diff_records([left], [right])
    assert report["differences"] == {"child_from_ner": 1}
    assert not report["passed"]


@pytest.mark.parametrize("field", ["stage1_candidates", "stage1_scores", "stage2_candidates", "stage2_scores"])
def test_candidate_none_against_empty_list_fails(field):
    base = _rec("x", cands=(), scores=(), stage1_candidates=[], stage1_scores=[])
    report = replay.diff_records([base], [dict(base, **{field: None})])
    assert report["differences"] == {field: 1}
    assert not report["passed"]


def test_core_fields_missing_on_both_sides_fail(tmp_path):
    left = tmp_path / "left.jsonl"
    left.write_text(json.dumps({"raw_affiliation": "x"}) + "\n")
    report = replay.diff_records(replay.read_records([str(left)]), replay.read_records([str(left)]))
    assert report["core_fields_not_compared"] == {"stage2_candidates": 1, "stage2_scores": 1}
    assert not report["passed"]
    assert "core fields not compared" in replay._format_summary(report)
    assert replay.main(["diff", str(left), str(left)]) == 1


def test_null_core_fields_on_both_sides_fail_and_empty_lists_pass():
    null = replay._to_jsonable({"raw_affiliation": "x"})
    report = replay.diff_records([null], [dict(null)])
    assert report["core_fields_not_compared"] == {}
    assert report["core_fields_not_lists"] == {"stage2_candidates": 1, "stage2_scores": 1}
    assert not report["passed"]
    assert "core fields not lists" in replay._format_summary(report)

    empty = replay._to_jsonable(_rec("x", cands=(), scores=()))
    report = replay.diff_records([empty], [dict(empty)])
    assert report["core_fields_not_lists"] == {}
    assert report["passed"]


@pytest.mark.parametrize("field", ["stage2_candidates", "stage2_scores"])
def test_null_core_field_on_one_side_fails(field):
    report = replay.diff_records([_rec("x")], [dict(_rec("x"), **{field: None})])
    assert report["core_fields_not_lists"] == {field: 1}
    assert not report["passed"]


def test_unequal_candidate_and_score_counts_fail():
    rec = _rec("x", cands=("https://ror.org/a", "https://ror.org/b"), scores=(0.9,))
    report = replay.diff_records([rec], [dict(rec)])
    assert report["differences"] == {}
    assert report["stage2_candidate_score_length_mismatches"] == {"left": 1, "right": 1}
    assert not report["passed"]
    assert "different numbers of stage2 candidates and scores: left 1, right 1" in replay._format_summary(report)

    report = replay.diff_records([_rec("x")], [_rec("x")])
    assert report["stage2_candidate_score_length_mismatches"] == {"left": 0, "right": 0}
    assert report["passed"]


def test_core_field_missing_on_one_string_fails():
    left = [_rec("x"), _rec("y")]
    right = [_rec("x"), {k: v for k, v in _rec("y").items() if k != "stage2_scores"}]
    report = replay.diff_records(left, right)
    assert report["core_fields_not_compared"] == {"stage2_scores": 1}
    assert not report["passed"]


def test_fields_missing_on_one_side_are_not_compared():
    left = _rec("x")
    right = _rec("x", stage1_candidates=["https://ror.org/a"], stage1_scores=[3.0])
    report = replay.diff_records([left], [right])
    assert report["passed"]
    assert "stage1_candidates" not in report["compared_fields"]
    assert report["fields_on_one_side_only"] == {
        "stage1_candidates": {"left": 0, "right": 1},
        "stage1_scores": {"left": 0, "right": 1},
    }
    assert "stage1_candidates (left 0, right 1)" in replay._format_summary(report)


def test_fields_are_collected_over_all_common_strings():
    left = [_rec("x"), _rec("y", top_candidate_display_name="A")]
    right = [_rec("x"), _rec("y", top_candidate_display_name="A")]
    report = replay.diff_records(left, right)
    assert "top_candidate_display_name" in report["compared_fields"]
    assert report["fields_on_one_side_only"] == {}
    assert report["passed"]


def test_full_recordings_report_no_one_sided_fields():
    rec = replay._to_jsonable(_rec("x", ror_version="v2.15-2026-10-20"))
    report = replay.diff_records([rec], [dict(rec)])
    assert report["fields_on_one_side_only"] == {}
    assert report["compared_fields"] == sorted(f for f in replay.OUTPUT_FIELDS if f != "raw_affiliation")


def test_missing_strings_fail():
    report = replay.diff_records([_rec("x"), _rec("y")], [_rec("x")])
    assert report["only_in_left"] == 1
    assert not report["passed"]


def test_conflicting_duplicates_fail():
    report = replay.diff_records([_rec("x"), _rec("x", main=("Other",))], [_rec("x")])
    assert report["duplicate_strings_with_conflicting_outputs"]["left"] == 1
    assert not report["passed"]


def test_read_texts_formats_and_directory_order(tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    for i in (10, 2, 1):
        (d / f"outputs_r{i}.jsonl").write_text(json.dumps({"raw_affiliation": f"s{i}"}) + "\n")
    assert replay.read_texts([str(d)]) == ["s1", "s2", "s10"]

    csv_path = tmp_path / "gold.csv"
    csv_path.write_text('original_affiliation,split\n"A, B",train\nC,test\n')
    assert replay.read_texts([str(csv_path)]) == ["A, B", "C"]

    txt = tmp_path / "in.txt"
    txt.write_bytes(b"one\r\n\r\ntwo\n")
    assert replay.read_texts([str(txt)]) == ["one", "two"]
    assert replay.dedup(["a", "b", "a"]) == ["a", "b"]


def test_cli_diff_exit_code(tmp_path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    left.write_text(json.dumps(_rec("x")) + "\n")
    right.write_text(json.dumps(_rec("x")) + "\n")
    assert replay.main(["diff", str(left), str(right)]) == 0
    right.write_text(json.dumps(_rec("x", cands=("https://ror.org/z",))) + "\n")
    report_path = tmp_path / "report.json"
    assert replay.main(["diff", str(left), str(right), "--report", str(report_path)]) == 1
    assert json.loads(report_path.read_text())["differences"] == {"top_id:different_org": 1}


def test_run_with_other_hash_seed_runs_a_subprocess(monkeypatch):
    calls = []

    def fake_run(cmd, env=None, **kwargs):
        calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 3)

    def no_execv(*args):
        raise AssertionError("os.execv would replace the calling process")

    monkeypatch.setenv("PYTHONHASHSEED", "7")
    monkeypatch.setattr(replay.subprocess, "run", fake_run)
    monkeypatch.setattr(replay.os, "execv", no_execv)
    argv = ["run", "--input", "in.txt", "--out", "out.jsonl", "--hash-seed", "0"]
    assert replay.main(argv) == 3
    [(cmd, env)] = calls
    assert cmd == [sys.executable, str(ROOT / "scripts" / "replay.py"), *argv]
    assert env["PYTHONHASHSEED"] == "0"
    assert os.environ["PYTHONHASHSEED"] == "7"


def test_run_hashes_the_ror_file_the_index_read(tmp_path, monkeypatch):
    ror_file = tmp_path / "ror-data.json"
    ror_file.write_bytes(b"[]")
    booster = tmp_path / "lightgbm_model.booster"
    booster.write_bytes(b"booster")
    paths = {"ror_data": "https://example.org/ror-data.json", "lightgbm_model": str(booster)}

    class FakeS2AFF:
        stage1_pipeline = stage2_pipeline = "python"

        def __init__(self, *args, **kwargs):
            pass

        def predict(self, texts):
            return [_rec(text) for text in texts]

    def module(name, **attrs):
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module("lightgbm")
    module("torch", __version__="0")
    module("s2aff", S2AFF=FakeS2AFF)
    module("s2aff.consts", PATHS=paths, PROJECT_ROOT_PATH=str(tmp_path), ROR_VERSION="v0")
    module("s2aff.model", NERPredictor=lambda **kwargs: None, PairwiseRORLightGBMReranker=lambda index: None)
    module("s2aff.ror", RORIndex=lambda: types.SimpleNamespace(ror_data_path=str(ror_file)))
    monkeypatch.setenv("PYTHONHASHSEED", "0")

    texts = tmp_path / "in.txt"
    texts.write_text("x\n")
    out = tmp_path / "out.jsonl"
    assert replay.main(["run", "--input", str(texts), "--out", str(out)]) == 0
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert meta["ror_data_sha256"] == hashlib.sha256(b"[]").hexdigest()
    assert meta["lightgbm_model_sha256"] == hashlib.sha256(b"booster").hexdigest()


@pytest.mark.requires_models
def test_replay_matches_recorded_gold_subset(tmp_path):
    from s2aff.consts import ROR_VERSION

    meta = json.loads(Path(str(FIXTURE) + ".meta.json").read_text())
    if meta["ror_version"] != ROR_VERSION:
        message = f"fixture recorded with ROR {meta['ror_version']}, this run loads {ROR_VERSION}; set S2AFF_ROR_VERSION"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    assert meta["stage1_pipeline"] == meta["stage2_pipeline"]

    out = tmp_path / "actual.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "replay.py"),
            "run",
            "--input",
            str(FIXTURE),
            "--out",
            str(out),
            "--batch-size",
            str(meta["batch_size"]),
            "--hash-seed",
            str(meta["python_hash_seed"]),
            "--pipeline",
            meta["stage1_pipeline"],
            "--keep-duplicates",
        ],
        cwd=ROOT,
        check=True,
    )
    actual_meta = json.loads(Path(str(out) + ".meta.json").read_text())
    for key in ("ror_data_sha256", "lightgbm_model_sha256"):
        assert actual_meta[key] == meta[key], (
            f"{key}: fixture recorded with {meta[key]}, this run loaded {actual_meta[key]}; the data or model file differs"
        )
    assert (actual_meta["stage1_pipeline"], actual_meta["stage2_pipeline"]) == (
        meta["stage1_pipeline"],
        meta["stage2_pipeline"],
    )

    report = replay.diff_records(replay.read_records([str(FIXTURE)]), replay.read_records([str(out)]))
    assert report["passed"], replay._format_summary(report)


@pytest.mark.requires_models
def test_stage_chunk_size_does_not_change_real_outputs(ner_predictor, ror_index, pairwise_model):
    from s2aff import S2AFF

    texts = [r["raw_affiliation"] for r in replay.read_records([str(FIXTURE)])]
    runs = [
        [replay._to_jsonable(r) for r in S2AFF(ner_predictor, ror_index, pairwise_model, stage_chunk_size=size).predict(texts)]
        for size in (1000, 7, 1)
    ]
    for other in runs[1:]:
        report = replay.diff_records(runs[0], other, atol=0, strict_ner_order=True)
        assert report["passed"], replay._format_summary(report)
