"""Measure one live GPU preset against independently saved, ID-aligned reader predictions."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from . import CARD_TOKENS, qcards, serving
from .cascade import (
    PRESETS,
    QWEN_COUNTS,
    Cascade,
    Prediction,
    offline,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)
from .eval import aligned, inputs, prediction
from .io import Row, digest, write_rows
from .predict import load_scorer, record
from .provenance import SUITES
from .reader import MMBERT, QWEN, Scorer
from .retriever import Index


def replay(
    preset: str,
    data: list[Row],
    name: str,
    mm: Path | None,
    qwen: Sequence[Path],
    *,
    routed_blend_weight: float = 0.0,
    routing_sharpen: float = 1.0,
    second_reader_band: tuple[float, float] | None = None,
) -> list[Prediction]:
    """Compute the reference separately, keeping GPU work outside this path."""

    def read(folder: Path) -> list[Prediction]:
        return [prediction(item) for item in aligned(data, folder / f"{name}.jsonl")]

    fast = read(mm) if mm else None
    slow = [read(folder) for folder in qwen]
    result = []
    for i in range(len(data)):
        f = fast[i] if fast else None
        q = [s[i] for s in slow]
        result.append(
            offline(
                preset,
                f,
                q,
                routed_blend_weight=routed_blend_weight,
                routing_sharpen=routing_sharpen,
                second_reader_band=second_reader_band,
            )
        )
    return result


def parity(a: Sequence[Prediction], b: Sequence[Prediction]) -> Row:
    """Count exact answer sets, including abstentions, and candidate-order agreement."""
    if not a:
        raise ValueError("Empty parity sample")
    same = lists = routed = probabilities = 0
    for left, right in zip(a, b, strict=True):
        same += set(left.answer) == set(right.answer)
        lists += left.candidates == right.candidates
        routed += left.routed == right.routed
        probabilities += left.probabilities == right.probabilities
    return {
        "rows": len(a),
        "answers_equal": same,
        "answer_fraction": same / len(a),
        "lists_equal": lists,
        "routing_equal": routed,
        "probabilities_equal": probabilities,
    }


def batch(pipeline: Cascade, texts: list[str]) -> list[Prediction]:
    """Bound packing memory even when timing old_test in its entirety."""
    return [p for i in range(0, len(texts), 512) for p in pipeline.predict(texts[i : i + 512])]


def measure(
    pipeline: Cascade, texts: list[str], reference: list[Prediction], repeats: int, *, strict: bool = False
) -> tuple[list[Prediction], Row]:
    """Synchronize the GPU around each end-to-end call, including preparation and retrieval."""
    if not texts or len(reference) != len(texts) or repeats < 1:
        raise ValueError("Invalid benchmark population or repeat count")
    for text in texts[:20]:
        pipeline.predict([text])
    batch(pipeline, texts[:64])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    rates = []
    predictions: list[Prediction] = []
    for _ in range(repeats):
        start = time.perf_counter()
        current = batch(pipeline, texts)
        torch.cuda.synchronize()
        rates.append(len(texts) / (time.perf_counter() - start))
        if len(texts) >= 2048:
            print(f"Batched pass {len(rates)}/{repeats} complete ({len(texts)} rows)", flush=True)
        if strict and predictions and predictions != current:
            raise ValueError("Nondeterministic graph predictions")
        if predictions and parity(predictions, current)["answers_equal"] != len(texts):
            raise ValueError("Nondeterministic repeated batched answers")
        predictions = current
    latency = []
    singles = []
    for text in texts:
        start = time.perf_counter()
        (single,) = pipeline.predict([text])
        torch.cuda.synchronize()
        latency.append((time.perf_counter() - start) * 1000)
        singles.append(single)
        if len(singles) % 2048 == 0:
            print(f"Batch 1 complete for {len(singles)}/{len(texts)} rows", flush=True)
    live = parity(predictions, reference)
    one = parity(predictions, singles)
    return predictions, {
        "rows": len(texts),
        "routed": sum(p.routed for p in predictions),
        "batched_lists_per_second": rates,
        "median_lists_per_second": float(np.median(rates)),
        "batch1_ms": dict(zip(("p50", "p95", "p99"), np.percentile(latency, [50, 95, 99]).tolist(), strict=True)),
        "resident_bytes": resident,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "live_vs_offline": live,
        "batch1_vs_batch": one,
        "pass": live["answers_equal"] * 2000 >= 1999 * len(texts)
        and one["answers_equal"] == len(texts)
        and (not strict or singles == predictions),
    }


def measure_graphs(
    pipeline: Cascade,
    texts: list[str],
    reference: list[Prediction],
    repeats: int,
    stages: dict[str, Index | Scorer],
) -> tuple[list[Prediction], Row]:
    """Compare graph serving to the same eager pipeline, outside timed regions."""
    eager = batch(pipeline, texts)
    with serving.cuda_graphs(*stages.values()):
        # Warm every eligible shape in this suite before recording GPU memory or rates.
        warm = batch(pipeline, texts)
        predictions, timing = measure(pipeline, texts, reference, repeats, strict=True)
        captures = {name: serving.captured_shapes(stage) for name, stage in stages.items()}
    timing["captured_shapes"] = captures
    timing["graph_vs_eager"] = parity(predictions, eager)
    timing["warmup_vs_eager"] = parity(warm, eager)
    timing["pass"] = timing["pass"] and any(captures.values()) and warm == eager == predictions
    return predictions, timing


def run(args: argparse.Namespace) -> Row:
    """Load only the selected tier, retaining separate measurements for each suite."""
    n = QWEN_COUNTS[args.preset]
    if len(args.qwen) != n or not args.mm:
        raise ValueError("Provide exactly the preset's deployed checkpoints and offline prediction folders")
    raw_qwen_bases = (
        args.qwen_base if isinstance(args.qwen_base, list) else ([args.qwen_base] if args.qwen_base else [])
    )
    if (n and not raw_qwen_bases) or not args.mm_base:
        raise ValueError("Missing local reader backbone")
    if n:
        if len(raw_qwen_bases) == 1:
            qwen_bases = [raw_qwen_bases[0]] * n
        elif len(raw_qwen_bases) == n:
            qwen_bases = list(raw_qwen_bases)
        else:
            raise ValueError("Supply one --qwen-base or one per --qwen reader")
    else:
        qwen_bases = []
    if len({digest(p) for p, _ in args.qwen}) != n or len({d.resolve() for _, d in args.qwen}) != n:
        raise ValueError("Accurate preset requires two independent Qwen runs")
    if not torch.cuda.is_available():
        raise RuntimeError("Live performance certification requires CUDA")
    cards_spec = getattr(args, "cards", None) or f"qcards@{CARD_TOKENS}"
    blend_w = validate_routed_blend_weight(getattr(args, "routed_blend_weight", 0.0))
    routing_a = validate_routing_sharpen(getattr(args, "routing_sharpen", 1.0))
    band2 = validate_second_reader_band(getattr(args, "second_reader_band", None))
    args.out.mkdir(parents=True, exist_ok=False)
    index = Index.load(args.retriever_base, args.retriever, args.release, "cuda")
    table, card_tokens = qcards.load_table(args.release / "ror_rich.jsonl", cards_spec)
    mm = load_scorer(MMBERT, args.mm_base, table, args.mm[0], "cuda", live=True, card_tokens=card_tokens)
    qwen = [
        load_scorer(QWEN, qb, table, p, "cuda", live=True, card_tokens=card_tokens)
        for qb, (p, _) in zip(qwen_bases, args.qwen, strict=True)
    ]
    pipeline = Cascade(
        index,
        mm,
        qwen,
        preset=args.preset,
        rr=not args.plain,
        routed_blend_weight=blend_w,
        routing_sharpen=routing_a,
        second_reader_band=band2,
    )
    stages: dict[str, Index | Scorer] = {"retriever": index, "mmbert": mm}
    for i, reader in enumerate(qwen, 1):
        stages[f"qwen_{i}"] = reader
    report: Row = {
        "cuda_graphs": args.cuda_graphs,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "preset": args.preset,
        "cards": cards_spec,
        "routed_blend_weight": blend_w,
        "routing_sharpen": routing_a,
        "second_reader_band": list(band2) if band2 is not None else None,
        "rr": not args.plain,
        "smoke": args.smoke,
        "seed": 0,
        "retriever": digest(args.retriever),
        "release": digest(args.release / "manifest.json"),
        "mm": digest(args.mm[0]),
        "qwen": [digest(p) for p, _ in args.qwen],
        "suites": {},
    }
    for name in SUITES:
        data = inputs(args.bench, name)
        reference = replay(
            args.preset,
            data,
            name,
            args.mm[1],
            [d for _, d in args.qwen],
            routed_blend_weight=blend_w,
            routing_sharpen=routing_a,
            second_reader_band=band2,
        )
        if args.smoke:
            subset = random.Random(0).sample(range(len(data)), 200)
            data = [data[i] for i in subset]
            reference = [reference[i] for i in subset]
        texts = [r["string"] for r in data]
        repeats = 1 if args.smoke else 3
        if args.cuda_graphs:
            predictions, timing = measure_graphs(pipeline, texts, reference, repeats, stages)
        else:
            predictions, timing = measure(pipeline, texts, reference, repeats)
        path = args.out / f"{name}.jsonl"
        write_rows(path, (record(r["id"], p) for r, p in zip(data, predictions, strict=True)))
        report["suites"][name] = timing | {"sha256": digest(path)}
        print(name, json.dumps(timing), flush=True)
        (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    for flag in ("bench", "retriever-base", "retriever", "release", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--mm-base", type=Path)
    parser.add_argument("--qwen-base", type=Path, action="append", default=[])
    parser.add_argument("--cards", default=f"qcards@{CARD_TOKENS}")
    parser.add_argument("--routed-blend-weight", type=float, default=0.0)
    parser.add_argument("--routing-sharpen", type=float, default=1.0)
    parser.add_argument("--second-reader-band", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"))
    parser.add_argument("--mm", type=Path, nargs=2, metavar=("CHECKPOINT", "PREDICTIONS"))
    parser.add_argument(
        "--qwen", type=Path, nargs=2, action="append", default=[], metavar=("CHECKPOINT", "PREDICTIONS")
    )
    parser.add_argument("--plain", action="store_true")
    parser.add_argument(
        "--cuda-graphs", action="store_true", help="Time CUDA graphs and require exact parity with live eager inference"
    )
    parser.add_argument("--smoke", action="store_true", help="Only 200 sampled rows per suite and one timed pass")
    report = run(parser.parse_args())
    if not all(t["pass"] for t in report["suites"].values()):
        raise SystemExit("Live parity criteria failed")


if __name__ == "__main__":
    main()
