"""Two-teacher hard pseudo-labeling at K=24 with strict confidence and agreement."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from . import HIGH, LOW, SEED, qcards
from .cascade import Prediction
from .data import load_clean, training_data, validate
from .io import Row, attach_lists, digest, rows, unique, write_rows
from .predict import load_scorer, predict
from .reader import QWEN


def label(record: Row, first: Prediction, second: Prediction, ancestors: Mapping[str, list[str]]) -> Row | None:
    """Keep only identical high-confidence sets, allowing their transitive ROR parents."""
    if len(first.candidates) != 24 or first.candidates != record["candidates"] or second.candidates != first.candidates:
        raise ValueError("Teacher candidates must align at K=24")
    if first.answer != second.answer:
        return None
    if not all(p < LOW or p > HIGH for p in first.probabilities + second.probabilities):
        return None
    need = first.answer
    optional = sorted({parent for rid in need for parent in ancestors[rid]} - set(need))
    return {
        "id": record["id"],
        "string": record["string"],
        "candidates": first.candidates,
        "required": need,
        "optional": optional,
        "former": [],
        "_source": "pseudo_clean",
    }


def score_teacher(path: Path, base: Path, table: qcards.Table, data: list[Row], device: str) -> list[Prediction]:
    """Load one seed, merge in fp32 and score only strings and candidates."""
    return list(predict(load_scorer(QWEN, base, table, path, device), data))


def check_teachers(paths: Sequence[Path], gold_hash: str, rich_hash: str) -> None:
    """Require two matched seeds, neither trained with silver labels."""
    configs = [torch.load(p, weights_only=True, mmap=os.name != "nt", map_location="cpu")["config"] for p in paths]
    if len(configs) != 2 or {c["seed"] for c in configs} != {SEED, SEED + 1}:
        raise ValueError("Expected two independent teacher seeds")
    for cfg in configs:
        if (
            cfg.get("clean_provenance") is not True
            or cfg.get("gold_sha256") != gold_hash
            or cfg.get("smoke")
            or cfg.get("model") != QWEN
            or cfg.get("arm") not in ("teacher", "clean_h1_s2")
            or cfg.get("rich_sha256") != rich_hash
            or cfg.get("epochs") != 3
            or cfg.get("lr") != 1e-4
        ):
            raise ValueError("Uncertified or smoke teacher")
    for key in ("arm", "lists_sha256", "base_config_sha256", "bce_norm", "pseudo_sha256"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"Teacher configuration mismatch: {key}")


def generate(args: argparse.Namespace) -> Row:
    """Publish hard labels and coverage diagnostics without access to discarded labels."""
    training_data(args.gold, None)
    gold_hash = digest(args.gold)
    check_teachers(args.teachers, gold_hash, digest(args.rich))
    if args.unlabeled.resolve().parent != args.gold.resolve().parent:
        raise ValueError("Gold and unlabeled sources must come from the same audited intake")
    data = attach_lists(load_clean(args.unlabeled, unlabeled=True), args.lists)
    table = qcards.Table(args.rich)
    meta = unique(rows(args.meta))
    ancestors = {rid: r["ancestors"] for rid, r in meta.items() if r["status"] != "withdrawn"}
    if set(ancestors) != set(table.meta):
        raise ValueError("ROR metadata and reader registry differ")
    args.out.mkdir(parents=True, exist_ok=False)
    first, second = [score_teacher(p, args.base, table, data, args.device) for p in args.teachers]
    result = [
        r for record, a, b in zip(data, first, second, strict=True) if (r := label(record, a, b, ancestors)) is not None
    ]
    validate(result)
    if not result:
        raise ValueError("No confident teacher agreement")
    path = args.out / "pseudo_clean_30k.jsonl"
    write_rows(path, result)
    report = {
        "input": len(data),
        "retained": len(result),
        "retention": len(result) / len(data),
        "empty_rate": sum(not r["required"] for r in result) / len(result),
        "with_optional": sum(bool(r["optional"]) for r in result),
        "teacher_agreement": sum(a.answer == b.answer for a, b in zip(first, second, strict=True)) / len(data),
        "teachers": [digest(p) for p in args.teachers],
        "gold_sha256": gold_hash,
        "unlabeled_sha256": digest(args.unlabeled),
        "lists_sha256": digest(args.lists),
        "set_point_labels_used": 0,
        "overlaps_after": 0,
        "files": {path.name: {"sha256": digest(path), "rows": len(result)}},
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "gold", "unlabeled", "lists", "rich", "meta", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, nargs=2, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    print(json.dumps(generate(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
