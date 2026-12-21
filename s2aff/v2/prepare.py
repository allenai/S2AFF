"""Build and audit the offline gold and unlabeled manifests from the pinned benchmark."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import GAP, GOLD, LABELS, SILVER, raw_strings, validate
from .io import Row, digest, rows, unique, write_rows
from .provenance import Holdouts

GOLD_COUNTS = dict(zip(GOLD, (18332, 6329, 3694, 1670, 811, 16762), strict=True))
SYNTH_SHA = "fb391d5f6d0cd53851c7d1cceaf1c111175e62447d7b8dee851915ccfee65dcd"


def labelled(path: Path, source: str, expected: int, sha: str) -> list[Row]:
    """Only allow verified inputs and project away non-training fields."""
    if path.resolve().stem in SILVER or digest(path) != sha:
        raise ValueError(f"Unverified input for {source}")
    records = []
    for row in rows(path):
        if set(row) - {"id", "string", "candidates", *LABELS, "promoted", "how", "change", "kind", "group"}:
            raise ValueError(f"Unexpected fields in {source}")
        records.append({k: row[k] for k in ("id", "string", "candidates", *LABELS)} | {"_source": source})
    if len(records) != expected:
        raise ValueError(f"Unexpected {source} count")
    return records


def apply_h1(gap: list[Row], folder: Path) -> Row:
    """Join the frozen H1 cells by script and group, guarding even against swapped weights."""
    weights = json.loads((folder / "pair/weights.json").read_bytes())
    meta = unique(rows(folder.parent / "train/metadata.jsonl"))
    groups = unique(rows(folder / "pool_final.jsonl"))
    cells = {(c["script"], c["group"]): c for c in weights["cells"] if c["accepted"]}
    observed: Counter[tuple[str, str]] = Counter()
    pdf = nonlatin = pdf_pos = nl_pos = 0
    for r in gap:
        uid = r["id"]
        m = meta[uid]
        key = (m.get("script") or "other", groups[uid]["group"])
        cell = cells[key]
        observed[key] += 1
        h = cell["weight"]
        if not math.isclose(h, len(gap) * cell["frame"] / (weights["supported"] * cell["accepted"])):
            raise ValueError("H1 weight inconsistent with selection frame")
        r["_sample_weight"] = h
        is_pdf = m["origin"] == "grobid.author_affiliation"
        is_nl = bool(m.get("script"))
        pdf += is_pdf
        nonlatin += is_nl
        pdf_pos += is_pdf and bool(r["required"])
        nl_pos += is_nl and bool(r["required"])
    total = math.fsum(r["_sample_weight"] for r in gap)
    effective = total**2 / math.fsum(r["_sample_weight"] ** 2 for r in gap)
    if (
        observed != {k: c["accepted"] for k, c in cells.items()}
        or not math.isclose(total, len(gap))
        or not math.isclose(effective, weights["effective_rows"])
        or (pdf, nonlatin) != (3015, 1974)
    ):
        raise ValueError("Incorrect H1 population or coverage")
    return {
        "weighted": len(gap),
        "cells": len(cells),
        "sum": total,
        "effective_rows": effective,
        "pdf": pdf,
        "non_latin": nonlatin,
        "pdf_positive": pdf_pos,
        "non_latin_positive": nl_pos,
    }


def intake(root: Path) -> tuple[list[Row], list[Row], Row]:
    """Collect raw intakes. Do not use silver candidate lists or labels."""
    data = root / "v2/data"
    gold = []
    hashes = {}
    manifest = data / "manifest.json"
    for name, n in GOLD_COUNTS.items():
        prefix = name.split("_")[0]
        src = manifest if prefix == "train" else data / f"manifest_{prefix}.json"
        entry = json.loads(src.read_bytes())
        if src != manifest and entry["manifest"] != digest(manifest):
            raise ValueError(f"{src.name} does not match the pinned base manifest")
        hashes[name] = entry["files"][name]["sha256"]
        gold.extend(labelled(data / f"{name}.jsonl", name, n, hashes[name]))
    synth = root / "exp_neon/v21_unified/synth_former.jsonl"
    hashes["synth_former"] = SYNTH_SHA
    gold.extend(labelled(synth, "synth_former", 1500, SYNTH_SHA))
    folder = root / "prod/s2_gap/gold"
    gap = []
    for name, n in (("pilot", 881), ("target", 3973)):
        path = folder / f"{name}_gold.jsonl"
        hashes[name] = json.loads((folder / f"{name}_checksums.json").read_bytes())[path.name]
        gap.extend(labelled(path, f"s2gap_{name}", n, hashes[name]))
    hashes["h1"] = digest(folder / "pair/weights.json")
    stats = apply_h1(gap, folder)
    unlabeled = []
    for name, n in zip(SILVER, (20000, 10000), strict=True):
        part = list(raw_strings(data / f"{name}.jsonl"))
        if len(part) != n:
            raise ValueError("Unexpected production string count")
        unlabeled.extend(part)
    gold.extend(gap)
    unique([*gold, *unlabeled])
    return validate(gold), validate(unlabeled, unlabeled=True), {"input_sha256": hashes, "H1": stats}


def prepare(root: Path, out: Path | None = None) -> Row:
    """Audit both intakes, then publish a fresh directory only if post-filter checks pass."""
    if out is not None and out.exists():
        raise FileExistsError("Choose a new clean-manifest directory")
    gold, unlabeled, report = intake(root)
    guard = Holdouts.from_bench(root)
    report["holdouts"] = guard.counts
    report["set_point_labels_used"] = 0
    files = {}
    report["files"] = files
    batches = {}
    for name, data in (("v2_clean_gold", gold), ("v2_unlabeled_prod", unlabeled)):
        kept, summary = guard.filter(data)
        _, audit = guard.filter(kept)
        if audit["excluded"] or not kept:
            raise ValueError("Holdout contamination or empty clean intake")
        if name == "v2_clean_gold" and sum(r["_source"] in GAP for r in kept) != 4854:
            raise ValueError("H1 cohort changed")
        summary["by_source_after"] = dict(Counter(r["_source"] for r in kept))
        report[name] = summary
        batches[f"{name}.jsonl"] = kept
    report["overlaps_after"] = 0
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            directory = Path(tmp) / "data"
            directory.mkdir()
            for file, items in batches.items():
                count = write_rows(directory / file, items)
                files[file] = {"rows": count, "sha256": digest(directory / file)}
            (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
            directory.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Omit for a read-only audit")
    args = parser.parse_args()
    print(json.dumps(prepare(args.bench, args.out), indent=2))


if __name__ == "__main__":
    main()
