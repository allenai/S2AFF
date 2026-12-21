"""Bind the balanced S2 reader recipes to the audited gold, teacher pair and held-out rankings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .data import BALANCE, CONTEXT, GAP, H2_EXTRA, KNOWLEDGE, LABELS, training_data, validate
from .io import Row, candidates, digest, rankings, rows, unique
from .provenance import COUNTS, SEALED

ARMS = ("arm1_h2_clean", "arm2_h2_abstain_know")


def _check_row(row: Row, original: Row | None, arm: str) -> None:
    """Check new S2 sources and preserve the original pseudo-labels even on retrieval misses."""
    source = row.get("_source")
    if len(candidates(row, 24)) != 24:
        raise ValueError("Expected a top-24 training list")
    if source in H2_EXTRA:
        if original is not None:
            raise ValueError("New S2 row overlaps the original intake")
    elif original is None or source != original["_source"] or row.get("string") != original["string"]:
        raise ValueError("Reader row outside the approved training pool")
    if source in (CONTEXT, KNOWLEDGE) and (arm != ARMS[1] or row.get("_sample_weight") != 1.0):
        raise ValueError("Only Arm 2 includes unit-weight abstention and knowledge examples")
    if source == "pseudo_clean":
        if original is None or any(row.get(k) != original[k] for k in LABELS):
            raise ValueError("Modified teacher labels")
        # The required positives were verified against teacher rankings before cross-fitting.
        # sample_ids restores missing positives for training only.
        validate([dict(row, candidates=original["candidates"])])
    else:
        validate([row], balanced=True)
        if source in (CONTEXT, KNOWLEDGE) and (
            bool(row["required"]) != (source == KNOWLEDGE) or not set(row["required"]) <= set(row["candidates"])
        ):
            raise ValueError("Invalid empty or unretrieved knowledge example")


def load(path: Path, arm: str, gold: Path, pseudo: Path, lists: Path) -> list[Row]:
    """Verify the final post-retrieval guard and exact ordered rankings before training."""
    if arm not in ARMS or path.name != f"{arm}.jsonl":
        raise ValueError("Mismatched H2 arm")
    guard = json.loads((path.parent / "guard.json").read_bytes())
    meta = guard.get("arms", {}).get(arm, {})
    if (
        guard.get("overlaps_after") != 0
        or guard.get("set_point_labels_used") != 0
        or guard.get("silver_label_fields_read_into_outputs") != 0
        or guard.get("holdouts") != {**COUNTS, SEALED: 29000, "s2_gap_full": 1945}
        or guard.get("extra_lists_applied") is not True
        or not guard.get("extra_lists_sha256")
        or not guard.get("crossfit_sha256")
        or meta.get("overlap", {}).get("excluded") != 0
        or meta.get("sha256") != digest(path)
        or meta.get("lists_sha256") != digest(lists)
        or guard.get("gold_sha256") != digest(gold)
        or guard.get("pseudo_sha256") != digest(pseudo)
        or guard.get("provenance_sha256") != digest(path.parent / "provenance.json")
    ):
        raise ValueError("Missing or inconsistent H2 provenance")
    source = unique(training_data(gold, pseudo))
    data = unique(rows(path))
    ranked = rankings([lists])
    if not data or len(data) != meta.get("rows") or list(data) != list(ranked):
        raise ValueError("H2 cohort or ranked-list coverage mismatch")
    counts = Counter(r.get("_source") for r in data.values())
    if counts != meta.get("sources") or not all(counts[key] for key in (*GAP, BALANCE, "pseudo_clean")):
        raise ValueError("Incomplete balanced cohort")
    if arm == ARMS[1] and not (counts[CONTEXT] and counts[KNOWLEDGE]):
        raise ValueError("Missing Arm 2 examples")
    for uid, row in data.items():
        if row.get("candidates") != ranked[uid]["candidates"]:
            raise ValueError("H2 candidate order mismatch")
        _check_row(row, source.get(uid), arm)
    if any(uid not in data for uid, r in source.items() if r["_source"] != "t2_train"):
        raise ValueError("Incomplete original training pool")
    return list(data.values())
