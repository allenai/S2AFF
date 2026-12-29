"""Build exact-coverage reader lists for the bootstrap teacher, cross-fit readers or evaluation."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .cascade import Search
from .data import GAP, GOLD, load_clean, training_data
from .io import Row, candidates, digest, rankings, unique, write_rows
from .provenance import COUNTS

if TYPE_CHECKING:
    from .retriever import Index


def project(records: Sequence[Row], files: Iterable[Path], *, own_former: bool = False) -> Iterator[Row]:
    """Join ID-only rankings to a retained cohort, dropping excluded intake rows.

    Source files may cover the unfiltered intake. Synthetic former examples use
    their own curated lists only for the initial teacher.
    """
    source = rankings(files)
    for r in records:
        item = r if own_former and r["_source"] == "synth_former" else source.get(r["id"])
        if item is None:
            raise ValueError("Incomplete source list coverage")
        yield {"id": r["id"], "candidates": candidates(item, 24)[:24]}


def ranked(index: Search, records: Sequence[Row], *, rr: bool) -> Iterator[Row]:
    """Search only strings, then restore IDs without passing labels into retrieval."""
    for offset in range(0, len(records), 256):
        batch = records[offset : offset + 256]
        results = index.search([r["string"] for r in batch], 24, rr=rr)
        for record, ids in zip(batch, results, strict=True):
            item = {"id": record["id"], "candidates": ids}
            if len(candidates(item, 24)) != 24:
                raise ValueError("Expected 24 ranked IDs")
            yield item


def load_index(base: Path, weights: Path, release: Path, device: str, fold: int | None) -> Index:
    """Do not use an in-fold model to construct a training list."""
    import torch

    from .retriever import Index

    config = torch.load(weights, map_location="cpu", weights_only=True, mmap=os.name != "nt")["config"]
    expected = None if fold is None else f"{fold}/2"
    if config.get("holdout") != expected or config.get("smoke"):
        raise ValueError("Unexpected retriever holdout or smoke checkpoint")
    return Index.load(base, weights, release, device)


def crossfit(records: Sequence[Row], indexes: Iterable[Search]) -> list[Row]:
    """Route every query through its held-out model and restore the input order."""
    from .retriever import row_fold

    result = {}
    unique(records)
    for fold, index in zip(range(2), indexes, strict=True):
        held = [r for r in records if row_fold(r) == fold]
        result.update(unique(ranked(index, held, rr=False)))
    return [result[r["id"]] for r in records]


def generate(args: argparse.Namespace) -> Row:
    """Write clean rankings, counts and checksums to a fresh directory."""
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}

    def save(name: str, records: Iterable[Row]) -> None:
        path = args.out / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        count = write_rows(path, records)
        files[path.relative_to(args.out).as_posix()] = {"sha256": digest(path), "rows": count}

    report: Row = {"mode": args.mode, "files": files}
    if args.mode == "bootstrap":
        gold = load_clean(args.gold)
        raw = load_clean(args.unlabeled, unlabeled=True)
        if args.gold.resolve().parent != args.unlabeled.resolve().parent:
            raise ValueError("Inputs must share an audited manifest")
        sources = [args.xfit4 / f"{name}.jsonl" for name in GOLD]
        save("gold", project(gold, [*sources, args.gap_lists], own_former=True))
        save("unlabeled", project(raw, [args.unlabeled_lists]))
        save("s2gap_train", project([r for r in gold if r["_source"] in GAP], [args.gap_lists]))
        report.update(gold_sha256=digest(args.gold), unlabeled_sha256=digest(args.unlabeled))
    elif args.mode == "crossfit":
        gold = load_clean(args.gold)
        raw = load_clean(args.unlabeled, unlabeled=True)
        if args.gold.resolve().parent != args.unlabeled.resolve().parent:
            raise ValueError("Inputs must share an audited manifest")
        records = gold + raw
        indexes = (
            load_index(args.base, w, d, args.device, i)
            for i, (w, d) in enumerate(zip(args.weights, args.releases, strict=True))
        )
        by_id = unique(crossfit(records, indexes))
        save("unlabeled", (by_id[r["id"]] for r in raw))
        for arm in ("clean_no_s2", "clean_h1_s2"):
            selected = training_data(args.gold, args.pseudo, include_s2=arm == "clean_h1_s2")
            save(arm, (by_id[r["id"]] for r in selected))
        report.update(
            checkpoints=[digest(p) for p in args.weights],
            gold_sha256=digest(args.gold),
            unlabeled_sha256=digest(args.unlabeled),
            pseudo_sha256=digest(args.pseudo),
        )
    elif args.mode == "eval":
        from .eval import inputs

        index = load_index(args.base, args.weights, args.release, args.device, None)
        for part in COUNTS:
            data = inputs(args.bench, part)
            for rr in (False, True):
                name = "rr" if rr else "plain"
                save(f"{name}/{part}", ranked(index, data, rr=rr))
        report["checkpoint"] = digest(args.weights)
    else:
        raise ValueError("Unknown list mode")
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    bootstrap = sub.add_parser("bootstrap", help="Assemble audited round-4 WDX lists")
    cross = sub.add_parser("crossfit", help="Generate round-5 out-of-fold WDX lists")
    evaluate = sub.add_parser("eval", help="Rank all four suites plus validation with and without +rr")
    for p in (bootstrap, cross, evaluate):
        p.add_argument("--out", type=Path, required=True)
    for p in (bootstrap, cross):
        p.add_argument("--gold", type=Path, required=True)
        p.add_argument("--unlabeled", type=Path, required=True)
    for p in (cross, evaluate):
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    bootstrap.add_argument("--xfit4", type=Path, required=True)
    bootstrap.add_argument("--gap-lists", type=Path, required=True)
    bootstrap.add_argument("--unlabeled-lists", type=Path, required=True)
    cross.add_argument("--pseudo", type=Path, required=True)
    cross.add_argument("--weights", nargs=2, type=Path, required=True, metavar=("F0", "F1"))
    cross.add_argument("--releases", nargs=2, type=Path, required=True, metavar=("F0", "F1"))
    evaluate.add_argument("--bench", type=Path, required=True)
    evaluate.add_argument("--weights", type=Path, required=True)
    evaluate.add_argument("--release", type=Path, required=True)
    print(json.dumps(generate(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
