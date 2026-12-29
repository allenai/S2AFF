"""File-level coverage, fold isolation and live/offline decision verification."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from s2aff.v2 import bench, lists, predict
from s2aff.v2.cascade import PRESETS, Cascade, Prediction
from s2aff.v2.io import Row, rows, write_rows
from s2aff.v2.retriever import row_fold

IDS = [f"r{k}" for k in range(24)]


class Search:
    def __init__(self, fold=None):
        self.fold = fold
        self.seen = []

    def search(self, texts, k, *, rr):
        self.seen.extend(texts)
        ids = IDS[::-1] if self.fold == 1 else IDS
        return [ids[:k] for _ in texts]


class Scores:
    def __init__(self, confidence):
        self.confidence = confidence

    def score(self, texts, lists):
        return [
            [self.confidence if t == "maybe" else 0.01] + [0.01] * (len(c) - 1)
            for t, c in zip(texts, lists, strict=True)
        ]


def test_bootstrap_projection_needs_no_model_stack(tmp_path):
    """Run the ranking join in a clean interpreter without installed ML packages."""
    path = tmp_path / "lists.jsonl"
    write_rows(path, [{"id": "query", "candidates": IDS}])
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import json, sys; from pathlib import Path; from s2aff.v2.lists import project; "
                "print(json.dumps(list(project([{'id': 'query'}], [Path(sys.argv[1])]))))"
            ),
            str(path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert json.loads(result.stdout) == [{"id": "query", "candidates": IDS}]


def test_crossfit_and_project(tmp_path):
    data: list[Row] = [{"id": str(i), "string": f"Affiliation {i}", "_source": "train_public"} for i in range(20)]
    data.append({"id": "extra", "string": data[0]["string"], "_source": "synth_former", "candidates": IDS})
    indexes = [Search(0), Search(1)]
    result = lists.crossfit(data, indexes)
    assert set(indexes[0].seen).isdisjoint(indexes[1].seen)
    assert all(index.seen for index in indexes)
    for row, item in zip(data, result, strict=True):
        assert item == {"id": row["id"], "candidates": IDS[::-1] if row_fold(row) == 1 else IDS}
    path = tmp_path / "ranks.jsonl"
    write_rows(path, result[:-1])
    assert list(lists.project(data[:10], [path])) == result[:10]
    with pytest.raises(ValueError, match="Incomplete"):
        list(lists.project(data, [path]))
    assert list(lists.project(data, [path], own_former=True))[-1]["candidates"] == IDS
    write_rows(path, [dict(result[0], required=[])])
    with pytest.raises(ValueError, match="only IDs"):
        list(lists.project(data[:1], [path]))
    with pytest.raises(ValueError):
        lists.crossfit(data, [indexes[0]])
    for config in ({"holdout": "1/2"}, {"holdout": "0/2", "smoke": 200}):
        torch.save({"config": config}, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match="holdout"):
            lists.load_index(tmp_path, tmp_path / "bad.pt", tmp_path, "cpu", 0)


@pytest.mark.parametrize("preset", PRESETS)
def test_live_and_replayed_files(tmp_path, monkeypatch, preset):
    fast, q1, q2 = Scores(0.3), Scores(0.99), Scores(0.01)
    samples = [{"string": t, "id": str(i)} for i, t in enumerate(["none", "maybe", "maybe"])]
    texts = [s["string"] for s in samples]
    for j, (scorer, k) in enumerate(((fast, 8), (q1, 12), (q2, 12))):
        directory = tmp_path / str(j)
        directory.mkdir()
        data: list[Row] = [dict(s, candidates=IDS[:k]) for s in samples]
        scored = [predict.record(r["id"], p) for r, p in zip(data, predict.predict(scorer, data), strict=True)]
        write_rows(directory / "t2_dev.jsonl", reversed(scored))
    ref = bench.replay(preset, samples, "t2_dev", tmp_path / "0", [tmp_path / "1", tmp_path / "2"])
    pipeline = Cascade(Search(), fast, [q1, q2], preset=preset)
    assert ref == bench.batch(pipeline, texts)
    with pytest.raises(ValueError):
        bench.parity(ref, ref[:1])
    # Exercise benchmark accounting on a CPU fixture without reporting simulated speed.
    for attr in (
        "synchronize",
        "reset_peak_memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, attr, lambda: 0)
    actual, report = bench.measure(pipeline, texts, ref, 2)
    assert actual == ref
    assert report["pass"]
    assert report["live_vs_offline"]["routing_equal"] == 3
    assert report["batch1_vs_batch"]["answers_equal"] == 3
    assert set(report["batch1_ms"]) == {"p50", "p95", "p99"}
    ref[0] = Prediction(IDS[:8], [1.0] * 8)
    assert not bench.measure(pipeline, texts, ref, 1)[1]["pass"]


def test_long_benchmark_reports_progress_outside_timings(monkeypatch, capsys):
    for name in (
        "synchronize",
        "reset_peak_memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    item = Prediction(IDS[:8], [0.01] * 8)
    pipeline = Cascade(Search(), Scores(0.01), preset="fast")
    _, report = bench.measure(pipeline, ["North"] * 2049, [item] * 2049, 1)
    progress = capsys.readouterr().out
    assert "Batched pass 1/1 complete (2049 rows)" in progress
    assert "Batch 1 complete for 2048/2049 rows" in progress
    assert report["rows"] == 2049 and report["pass"]


def test_evaluation_lists_include_validation(tmp_path, monkeypatch):
    data = [{"string": "A", "id": "a", "required": []}]
    monkeypatch.setattr(lists, "load_index", lambda *a: Search())
    monkeypatch.setattr("s2aff.v2.eval.inputs", lambda *a: data)
    checkpoint = tmp_path / "ckpt"
    checkpoint.write_bytes(b"placeholder")
    args = argparse.Namespace(
        mode="eval",
        out=tmp_path / "eval",
        base=tmp_path,
        weights=checkpoint,
        device="cpu",
        bench=tmp_path,
        release=tmp_path,
    )
    report = lists.generate(args)
    assert len(report["files"]) == 10
    for directory in ("rr", "plain"):
        for name in ("old_test", "t2_dev", "prod_dev", "s2_gap_dev", "validation"):
            path = args.out / directory / f"{name}.jsonl"
            assert list(rows(path)) == [{"id": "a", "candidates": IDS}]


@pytest.mark.parametrize("fault", ["none", "probability", "rank", "routing", "fallback"])
def test_cuda_graph_benchmark_cli(tmp_path, monkeypatch, fault):
    """Exercise CLI routing and parity gates without timing a real evaluation suite."""
    search, mm, qwen = Search(), Scores(0.3), Scores(0.99)
    data = [{"id": "a", "string": "maybe"}, {"id": "b", "string": "none"}]
    name = "fixture"
    for role, scorer, k in (("mm", mm, 8), ("qw", qwen, 12)):
        (tmp_path / role).mkdir()
        records = [dict(r, candidates=IDS[:k]) for r in data]
        predictions = predict.predict(scorer, records)
        write_rows(
            tmp_path / role / f"{name}.jsonl",
            (predict.record(row["id"], p) for row, p in zip(data, predictions, strict=True)),
        )
    weight = tmp_path / "weights"
    weight.write_bytes(b"fixture")
    (tmp_path / "manifest.json").write_text("{}")
    calls = []

    @contextmanager
    def graphs(*stages):
        assert stages == (search, mm, qwen)
        assert search.seen == ["maybe", "none"]
        calls.append("start")
        if fault == "probability":
            qwen.confidence = 0.98
        elif fault == "rank":
            search.fold = 1
        elif fault == "routing":
            mm.confidence = 0.99
        try:
            yield
        finally:
            calls.append("end")

    monkeypatch.setattr(bench, "SUITES", (name,))
    monkeypatch.setattr(bench, "inputs", lambda *_: data)
    monkeypatch.setattr(bench.Index, "load", lambda *_: search)
    monkeypatch.setattr(bench.qcards, "Table", lambda *_: None)
    monkeypatch.setattr(bench, "load_scorer", lambda role, *a, **kw: mm if role == bench.MMBERT else qwen)
    monkeypatch.setattr(bench.serving, "cuda_graphs", graphs)
    monkeypatch.setattr(bench.serving, "captured_shapes", lambda stage: int(fault != "fallback"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test fixture")
    for attr in (
        "synchronize",
        "reset_peak_memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, attr, lambda: 0)
    out = tmp_path / "out"
    argv = ["bench", "--cuda-graphs", "--out", str(out)]
    for flag in ("bench", "retriever-base", "release", "mm-base", "qwen-base"):
        argv.extend([f"--{flag}", str(tmp_path)])
    argv.extend(["--retriever", str(weight), "--mm", str(weight), str(tmp_path / "mm")])
    argv.extend(["--qwen", str(weight), str(tmp_path / "qw")])
    monkeypatch.setattr(sys, "argv", argv)
    if fault == "none":
        bench.main()
    else:
        with pytest.raises(SystemExit, match="parity"):
            bench.main()
    assert calls == ["start", "end"]
    report = json.loads((out / "benchmark.json").read_bytes())
    assert report["cuda_graphs"] is True
    timing = report["suites"][name]
    assert timing["pass"] == (fault == "none")
    assert set(timing["captured_shapes"]) == {"retriever", "mmbert", "qwen_1"}
    assert timing["graph_vs_eager"] == timing["warmup_vs_eager"]
    parity = timing["graph_vs_eager"]
    assert parity["rows"] == 2
    if fault == "probability":
        assert parity["answers_equal"] == 2 and parity["probabilities_equal"] == 1
    if fault == "routing":
        assert parity["routing_equal"] == 1
    if fault == "rank":
        assert parity["lists_equal"] == 0
