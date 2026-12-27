"""Score fixed reader lists, or verify fp16 answer parity after the fp32 LoRA merge."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

from . import CARD_TOKENS, qcards
from .cascade import FAST_K, QWEN_K, Prediction, Scores
from .eval import inputs
from .io import Row, attach_lists, digest, write_rows
from .provenance import SUITES
from .reader import MMBERT, QWEN, Reader, Scorer


def fp16_qwen(
    base: Path,
    table: qcards.Table,
    checkpoint: Path,
    device: str,
    *,
    merge: bool,
    card_tokens: int = CARD_TOKENS,
) -> Scorer:
    """Use the serving encoder precision, fp32 head and Qwen token budget for merge checks."""
    reader, builder = Reader.load(QWEN, base, table, checkpoint, merge=merge, card_tokens=card_tokens)
    return Scorer(reader, builder, device, fp16=True, budget=1024, size=8)


def load_scorer(
    model: str,
    base: Path,
    table: qcards.Table,
    checkpoint: Path,
    device: str,
    *,
    merge: bool = True,
    live: bool = False,
    card_tokens: int = CARD_TOKENS,
) -> Scorer:
    """Use identical CUDA shapes for the offline reference and the live service."""
    cuda = torch.device(device).type == "cuda"
    if cuda and model == QWEN:
        return fp16_qwen(base, table, checkpoint, device, merge=merge, card_tokens=card_tokens)
    reader, builder = Reader.load(model, base, table, checkpoint, merge=merge, card_tokens=card_tokens)
    if cuda:
        budget, size = 4096, 16
    else:
        budget, size = (16384, 64) if live else (4096, 8)
    return Scorer(reader, builder, device, fp16=cuda, budget=budget, size=size)


def predict(scorer: Scores, data: Sequence[Row]) -> Iterator[Prediction]:
    """Score bounded blocks using only the string and its candidate IDs."""
    for i in range(0, len(data), 512):
        batch = data[i : i + 512]
        lists = [r["candidates"] for r in batch]
        scores = scorer.score([r["string"] for r in batch], lists)
        for ids, probs in zip(lists, scores, strict=True):
            yield Prediction(ids, probs)


def record(uid: str, pred: Prediction) -> Row:
    """Persist aligned probabilities and the exact answer used for parity checks."""
    return {
        "id": uid,
        "candidates": pred.candidates,
        "probabilities": pred.probabilities,
        "ror_ids": pred.answer,
        "routed": pred.routed,
    }


def verify_merge(
    base: Path,
    checkpoint: Path,
    table: qcards.Table,
    data: list[Row],
    *,
    card_tokens: int = CARD_TOKENS,
) -> Row:
    """Compare two independently loaded fp16 readers on the same 200 t2_dev examples."""
    if len(data) != 200 or not torch.cuda.is_available():
        raise ValueError("Merge verification requires CUDA and exactly 200 rows")
    state = torch.load(checkpoint, weights_only=True, mmap=os.name != "nt", map_location="cpu")
    if not isinstance(state, dict) or "adapter" not in state or not isinstance(state["adapter"], dict):
        raise ValueError("Expected a LoRA adapter checkpoint")
    adapter_params = sum(t.numel() for t in state["adapter"].values())

    def run(merge: bool) -> list[Prediction]:
        scorer = load_scorer(QWEN, base, table, checkpoint, "cuda", merge=merge, card_tokens=card_tokens)
        return list(predict(scorer, data))

    before = run(False)
    after = run(True)
    return merge_parity(before, after) | {
        "seed": 0,
        "gpu": torch.cuda.get_device_name(),
        "adapter_params": adapter_params,
    }


def merge_parity(before: list[Prediction], after: list[Prediction]) -> Row:
    """Measure the effect of merging on exactly 200 aligned K=12 serving predictions."""
    if (
        len(before) != 200
        or len(after) != 200
        or any(a.candidates != b.candidates or len(a.candidates) != QWEN_K for a, b in zip(before, after, strict=True))
    ):
        raise ValueError("Expected 200 aligned Qwen candidate lists at K=12")
    flips = sum(a.answer != b.answer for a, b in zip(before, after, strict=True))
    diff = max(
        abs(x - y)
        for a, b in zip(before, after, strict=True)
        for x, y in zip(a.probabilities, b.probabilities, strict=True)
    )
    return {
        "rows": len(before),
        "flips": flips,
        "max_probability_delta": diff,
        "merge": "fp32",
        "serving": "fp16",
    }


def run(args: argparse.Namespace) -> Row:
    """Write predictions for all four suites or a merge check, without tuning a threshold."""
    args.out.mkdir(parents=True, exist_ok=False)
    k = FAST_K if args.model == MMBERT else QWEN_K
    cards_spec = getattr(args, "cards", None) or f"qcards@{CARD_TOKENS}"
    _, card_tokens = qcards.parse_spec(cards_spec)
    report: Row = {
        "checkpoint": digest(args.checkpoint),
        "model": args.model,
        "cards": cards_spec,
        "k": k,
        "device": args.device,
        "rich_sha256": digest(args.rich),
        "lists_sha256": {},
    }
    if args.verify_merge:
        if args.model != QWEN or args.device != "cuda":
            raise ValueError("Use a Qwen adapter and CUDA for merge verification")
        path = args.lists / "t2_dev.jsonl"
        data = random.Random(0).sample(attach_lists(inputs(args.bench, "t2_dev"), path, k), 200)
        table, card_tokens = qcards.load_table(args.rich, cards_spec, only={c for r in data for c in r["candidates"]})
        report["lists_sha256"]["t2_dev"] = digest(path)
        report.update(verify_merge(args.base, args.checkpoint, table, data, card_tokens=card_tokens))
    else:
        table, card_tokens = qcards.load_table(args.rich, cards_spec)
        scorer = load_scorer(args.model, args.base, table, args.checkpoint, args.device, card_tokens=card_tokens)
        report["suites"] = {}
        for name in SUITES:
            path = args.lists / f"{name}.jsonl"
            data = attach_lists(inputs(args.bench, name), path, k)
            report["lists_sha256"][name] = digest(path)
            out = args.out / f"{name}.jsonl"
            count = write_rows(out, (record(r["id"], p) for r, p in zip(data, predict(scorer, data), strict=True)))
            report["suites"][name] = {"rows": count, "sha256": digest(out)}
            print(name, count, flush=True)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bench", "base", "checkpoint", "rich", "lists", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", choices=(MMBERT, QWEN), required=True)
    parser.add_argument("--cards", default=f"qcards@{CARD_TOKENS}", help="Card spec (e.g. qcards@64 or qcards-v2.1@96)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--verify-merge", action="store_true")
    report = run(parser.parse_args())
    print(json.dumps(report, indent=2))
    if report.get("flips"):
        raise SystemExit("Merged answers changed")


if __name__ == "__main__":
    main()
