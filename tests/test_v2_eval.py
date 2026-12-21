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
