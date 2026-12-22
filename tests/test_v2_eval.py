"""Four-suite scoring, coverage checks and paired decision boundaries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest
from s2aff.v2 import eval as scoring
from s2aff.v2.io import write_rows


def test_exact_and_prediction_alignment(tmp_path):
    g = {"id": "a", "required": ["1"], "optional": ["2"]}
    assert scoring.exact(g, ["1"])
    assert scoring.exact(g, ["2", "1"])
    assert not scoring.exact(g, ["2"])
    assert not scoring.exact(g, ["1", "3"])
    assert scoring.answer({"candidates": ["1", "2"], "probabilities": [0.5, 0.49]}) == ["1"]
    assert scoring.answer({"ror_ids": []}) == []
    with pytest.raises(ValueError):
        scoring.answer({"candidates": ["1"], "probabilities": [1.0], "ror_ids": []})
    for bad in (
        {"ror_ids": ["x", "x"]},
        {"candidates": ["x", "x"], "probabilities": [0, 1]},
        {"candidates": ["x"], "probabilities": [float("nan")]},
    ):
        with pytest.raises(ValueError):
            scoring.answer(bad)
    path = tmp_path / "pred.jsonl"
    for ids in ([], ["b"], ["a", "a"], ["a", "b"]):
        write_rows(path, ({"id": x} for x in ids))
        with pytest.raises(ValueError):
            scoring.aligned([g], path)
    write_rows(path, [{"id": "b"}, {"id": "a"}])
    assert scoring.aligned([g, {"id": "b"}], path) == [{"id": "a"}, {"id": "b"}]


def test_mrr_successors_and_completeness():
    gold = [{"required": []}, {"required": ["w", "12"]}, {"required": ["24", "missing"]}]
    ranked = [{"candidates": [str(i) for i in range(1, 25)]}] * 3
    metrics = scoring.retrieval(gold, ranked, {"w": "8"})
    assert metrics["complete@8"].tolist() == [100, 0, 0]
    assert metrics["complete@12"].tolist() == [100, 100, 0]
    assert metrics["complete@24"].tolist() == [100, 100, 0]
    np.testing.assert_allclose(metrics["mrr_first_at_24"], [np.nan, 1 / 8, 1 / 24])
    np.testing.assert_allclose(metrics["mrr_deep_at_24"], [np.nan, 1 / 12, 0])
    report = scoring.summarize(
        scoring.Suite(gold, {"all": [np.arange(3)]}), {"a": metrics, "b": metrics}, [("a", "b")], {}
    )
    assert report["all"]["mrr_first_at_24"]["n"] == 2
    assert report["all"]["complete@8"]["n"] == 3
    assert report["all"]["mrr_deep_at_24"]["pairs"]["a-b"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="successor"):
        scoring.retrieval(gold, ranked, {"1": "2"})


def test_macro_stratified_bootstrap_and_paired_seed_means():
    a = np.array([100.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 100.0, 100.0, 100.0])
    groups = {"macro": [np.array([0]), np.arange(1, 4)], "all": [np.arange(4)]}
    systems = {"a": {"exact": a}, "b": {"exact": b}, "c": {"exact": a}}
    report = scoring.summarize(
        scoring.Suite([{}] * 4, groups), systems, [("a", "b"), ("three", "b")], {"three": ["a", "b", "c"]}
    )
    macro = report["macro"]["exact"]
    assert macro["pairs"]["a-b"] == {"delta": 0, "ci95": [0, 0], "wins": 1, "losses": 3}
    micro = report["all"]["exact"]
    assert micro["pairs"]["a-b"] == {"delta": -50, "ci95": [-100, 50], "wins": 1, "losses": 3}
    assert micro["systems"]["three"] == pytest.approx(125 / 3)
    assert micro["pairs"]["three-b"]["delta"] == pytest.approx(-100 / 3)
    assert micro["sd"]["three"] == pytest.approx(np.std([25, 75, 25], ddof=1))


def test_gate_counts_not_rounded():
    pdf = {"wins": 3, "losses": 2}
    assert scoring.gate_b({"wins": 0, "losses": 27}, pdf)["pass"]
    assert not scoring.gate_b({"wins": 0, "losses": 28}, pdf)["pass"]
    assert not scoring.gate_b({"wins": 10, "losses": 0}, {"wins": 1, "losses": 1})["pass"]


def test_pareto_and_aligned_ensemble(tmp_path):
    gold = [{"id": "a", "required": ["1"], "optional": []}]
    paths = {}
    for name, size, p in [("mm", 8, 0.4), ("q1", 12, 0.8), ("q2", 12, 0.1)]:
        path = tmp_path / name
        paths[name] = path
        write_rows(
            path,
            [
                {
                    "id": "a",
                    "candidates": [str(i + 1) for i in range(size)],
                    "probabilities": [p] + [0.0] * (size - 1),
                }
            ],
        )
    scores = scoring.readers(gold, paths, {"ens": ["q1", "q2"]}, ["mm", "q1", "q2"])
    expected = {"fast": 0, "balanced": 100, "accurate": 0, "single_qwen": 100, "ens": 0}
    for key, value in expected.items():
        assert scores[key]["exact"].tolist() == [value]
    for names in (["q1", "q1"], ["mm", "q1"]):
        with pytest.raises(ValueError):
            scoring.readers(gold, paths, {"ens": names}, None)
    with pytest.raises(ValueError):
        scoring.named(["a=here", "a=there"])


@pytest.mark.integration
def test_archived_four_suite_scores():
    if not os.getenv("S2AFF_BENCH"):
        pytest.skip("Set S2AFF_BENCH to score the pinned four-suite archive")
    bench = Path(os.environ["S2AFF_BENCH"])
    archive = bench / "prod/s2_gap/gold/results/gap_qwen17/epoch-3.eval24.gemma2r2_wdx"
    args = argparse.Namespace(
        bench=bench,
        system=[f"archive={archive}"],
        pair=[],
        gate_b=None,
        seeds=[],
        ensemble=[],
        pareto=None,
        retrieval=False,
        successors=None,
    )
    results = scoring.evaluate(args)["suites"]
    for name, part in results.items():
        expected = json.loads((archive / f"{name}.json").read_bytes())
        assert expected["tau"] == 0.5
        assert part["all"]["exact"]["systems"]["archive"] == pytest.approx(
            expected["slices"]["all"]["exact"], abs=0.00051
        )
    assert results["old_test"]["macro"]["exact"]["n"] == 54616
    assert results["old_test"]["former"]["exact"]["n"] == 117
    assert results["s2_gap_dev"]["pdf"]["exact"]["n"] == 1066
    assert results["s2_gap_dev"]["non_latin"]["exact"]["n"] == 616


def test_optional_and_resolved_link_counts_are_neutral():
    gold = [
        {"required": ["a", "b"], "optional": ["w"]},
        {"required": ["a", "old"], "optional": []},
        {"required": [], "optional": ["w"]},
    ]
    scores = scoring.accuracy(gold, [["a", "w", "x"], ["a", "old"], ["w"]], {"old": "a"})
    assert scores["exact"].tolist() == [0, 100, 100]
    assert scores["links"].tolist() == [[1, 1, 1], [1, 0, 0], [0, 0, 0]]
    data = scoring.Suite(gold, {"all": [np.arange(3)], "macro": [np.array([0]), np.array([1, 2])]})
    result = scoring.summarize(data, {"a": scores}, [], {})
    assert result["all"]["exact"]["systems"]["a"] == (2 / 3) * 100
    assert result["all"]["link_f1"]["systems"]["a"] == pytest.approx(200 / 3)
    assert result["macro"]["link_f1"]["systems"]["a"] == 75


def test_paired_link_f1_resamples_whole_rows_and_seed_means():
    gold = [{"required": ["a", "b"], "optional": []}, {"required": [], "optional": []}]
    a = scoring.accuracy(gold, [["a"], []])
    b = scoring.accuracy(gold, [["a", "b"], ["x"]])
    data = scoring.Suite(gold, {"all": [np.arange(2)], "empty": [np.array([1])]})
    result = scoring.summarize(
        data, {"a": a, "b": b, "c": a}, [("a", "b"), ("a", "c"), ("three", "b")], {"three": ["a", "b", "c"]}
    )
    cell = result["all"]["link_f1"]
    diff = 200 / 3 - 80
    assert cell["systems"]["three"] == pytest.approx((400 / 3 + 80) / 3)
    assert cell["sd"]["three"] == pytest.approx(np.std([200 / 3, 80, 200 / 3], ddof=1))
    assert cell["pairs"]["a-b"]["delta"] == pytest.approx(diff)
    assert cell["pairs"]["a-b"]["ci95"] == pytest.approx([-100 / 3, 100])
    assert cell["pairs"]["three-b"]["ci95"] == pytest.approx([-200 / 9, 200 / 3])
    assert cell["pairs"]["a-c"] == {"delta": 0, "ci95": [0, 0]}
    assert result["empty"]["link_f1"]["pairs"]["a-b"] == {"delta": 100, "ci95": [100, 100]}


def test_extended_development_gold_is_opt_in_and_checked(tmp_path, monkeypatch):
    dev = {"id": "a", "string": "A", "required": ["one"], "optional": []}
    monkeypatch.setattr(scoring, "inputs", lambda root, name: [dev])
    monkeypatch.setattr(scoring, "FULL_SLICES", {"gold": 1, "knowledge": 1, "context_empty": 1})
    path = tmp_path / "dev_extended.jsonl"
    rows = [
        dict(dev, _slice="gold"),
        dict(dev, id="b", _slice="knowledge"),
        dict(dev, id="c", _slice="context_empty", required=[]),
    ]
    write_rows(path, rows)
    with pytest.raises(ValueError, match="missing"):
        scoring.suite(tmp_path, "s2_gap_full")
    data = scoring.suite(tmp_path, "s2_gap_full", full=path)
    assert {name: masks[0].tolist() for name, masks in data.slices.items()} == {
        "all": [0, 1, 2],
        "gold": [0],
        "knowledge": [1],
        "context_empty": [2],
    }
    for corrupt in (dict(rows[0], required=[]), dict(rows[0], _slice="knowledge"), rows[1]):
        write_rows(path, [corrupt, *rows[1:]])
        with pytest.raises(ValueError):
            scoring.suite(tmp_path, "s2_gap_full", full=path)


@pytest.mark.integration
def test_gate1_archived_points_and_paired_intervals():
    """Verify all 30 full-coverage slices against the independent archived Gate 1 report."""
    if not os.getenv("S2AFF_BENCH"):
        pytest.skip("Set S2AFF_BENCH for Gate 1 archive parity")
    bench = Path(os.environ["S2AFF_BENCH"])
    research = bench / "exp_neon"
    audit = research / "v24_gate1_competitors"
    fixtures = research / "v22_final_ablation/results"
    reference = audit / "results/gate1.json"
    if not reference.exists():
        pytest.skip("Optional Gate 1 archive is unavailable")
    suffix = "epoch-3.weights.eval8.specter3b5_wdx"
    args = argparse.Namespace(
        bench=bench,
        system=[
            f"left={fixtures / 'm_a2_16/m_a2_16' / suffix}",
            f"right={fixtures / 's0/base_m16' / suffix}",
        ],
        pair=[("left", "right")],
        gate_b=None,
        seeds=[],
        ensemble=[],
        pareto=None,
        retrieval=False,
        successors=bench / "inputs/ror_maps.json",
        s2_gap_full=research / "v22_abstain_knowledge/dev_s2_gap_full_slices.jsonl",
    )
    result = scoring.evaluate(args)
    expected = json.loads(reference.read_bytes())["suites"]
    assert result["draws"] == 2000 and result["seed"] == 0
    assert result["suites"]["old_test"]["all"] == result["suites"]["old_test"]["micro"]
    count = 0
    for part, slices in expected.items():
        for label, archived in slices.items():
            if label.startswith("cov:"):
                continue
            cell = result["suites"][part][label]
            pair = archived["pairs"]["v22f_fast|v22c_fast"]
            for metric in ("exact", "link_f1"):
                actual = cell[metric]
                assert actual["n"] == archived["n"]
                for name, key in (("left", "v22f_fast"), ("right", "v22c_fast")):
                    assert actual["systems"][name] == archived["systems"][key][metric]
                observed = actual["pairs"]["left-right"]
                assert observed["delta"] == pair[metric]["delta"]
                assert observed["ci95"] == pair[metric]["ci95"]
                if metric == "exact":
                    assert observed["wins"] == pair[metric]["wins"]
                    assert observed["losses"] == pair[metric]["losses"]
            count += 1
    assert count == 30


def test_empty_retrieval_slice_has_no_mrr_population():
    gold = [{"required": []}]
    scores = scoring.retrieval(gold, [{"candidates": [str(i) for i in range(24)]}], {})
    data = scoring.Suite(gold, {"context_empty": [np.array([0])]})
    cell = scoring.summarize(data, {"a": scores, "b": scores}, [("a", "b")], {})["context_empty"]
    assert cell["complete@8"]["systems"]["a"] == 100
    assert cell["mrr_first_at_24"] == {"n": 0, "systems": {"a": None, "b": None}, "pairs": {}}
    json.dumps(cell, allow_nan=False)
