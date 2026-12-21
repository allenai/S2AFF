"""Strict, manifest-bound training data. Silver inputs have a separate text-only reader."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from .io import Row, candidates, check_input, digest, rows, unique

GOLD = ("train_public", "train_prod", "t2_train", "t3_train", "t4_train", "ror_train")
GAP = ("s2gap_pilot", "s2gap_target")
BALANCE = "s2gap_balance"
CONTEXT = "s2gap_context_empty"
KNOWLEDGE = "s2gap_knowledge"
H2_EXTRA = (BALANCE, CONTEXT, KNOWLEDGE)
TEACHER = (*GOLD, "synth_former", *GAP)
UNLABELED = ("t3_unlabeled", "t4_unlabeled")
LABELS = ("required", "optional", "former")
ALLOWED = {"id", "string", "_source", "candidates", *LABELS, "_sample_weight"}
SILVER = ("t3_silver", "t4_silver")
# Only these first two fields can cross the boundary. Do not decode a line
# into a dict and then drop its labels. Fail closed if the projection changes.
PREFIX = re.compile(r'^\s*\{\s*"id"\s*:\s*"(T\d{6})"\s*,\s*"(?:string|affiliation)"\s*:\s*')


def raw_strings(path: Path) -> Iterator[Row]:
    """Extract just a production join key and text, without deserializing later fields."""
    if path.stem not in SILVER or path.resolve().stem not in SILVER:
        raise ValueError("Expected a t3 or t4 production string file")
    decoder = json.JSONDecoder()
    with path.open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            match = PREFIX.match(line)
            if not match or not line.startswith('"', match.end()):
                raise ValueError(f"Unexpected production record prefix at line {i}")
            text, end = decoder.raw_decode(line, match.end())
            if not text or not line[end:].lstrip().startswith((",", "}")):
                raise ValueError(f"Invalid production string at line {i}")
            yield {"id": match[1], "string": text, "_source": path.stem.replace("silver", "unlabeled")}


def validate(records: Iterable[Row], *, unlabeled: bool = False, balanced: bool = False) -> list[Row]:
    """Allow only explicit gold, former-only synthetic rows and two-teacher hard labels."""
    result = list(unique(records).values())
    for r in result:
        source = r.get("_source")
        if not isinstance(r.get("string"), str) or not r["string"]:
            raise ValueError("Missing affiliation string")
        if unlabeled:
            if source not in UNLABELED or set(r) != {"id", "string", "_source"}:
                raise ValueError("Unexpected source or label fields in unlabeled data")
            continue
        if (source not in (*TEACHER, "pseudo_clean") and not (balanced and source in H2_EXTRA)) or set(r) - ALLOWED:
            raise ValueError("Disallowed source or fields in clean training data")
        if any(not isinstance(r.get(k), list) for k in LABELS):
            raise ValueError("Missing label tier")
        tiers = [c for k in LABELS for c in r[k]]
        if any(not isinstance(c, str) or not c or c.lower() in (*SILVER, "set_point") for c in tiers) or len(
            tiers
        ) != len(set(tiers)):
            raise ValueError("Invalid or overlapping label tiers")
        if (source == "synth_former" or r["id"].startswith("synth|")) and (
            source != "synth_former" or not r["id"].startswith("synth|former") or not r["former"]
        ):
            raise ValueError("Only synthetic former rows are allowed")
        if source in GAP or (balanced and source in H2_EXTRA):
            w = r.get("_sample_weight")
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
                raise ValueError("Missing or invalid H1 or H2 weight")
        elif "_sample_weight" in r:
            raise ValueError("Only S2 gap gold carries an H1 or H2 weight")
        candidates(r, 24)
        if source == "pseudo_clean" and (r["former"] or not set(r["required"]) <= set(r["candidates"])):
            raise ValueError("Unexpected pseudo-labels")
    return result


def load_clean(path: Path, *, unlabeled: bool = False) -> list[Row]:
    """Require a clean audit, file-specific digest and row count at both trainer boundaries."""
    check_input(path)
    manifest = json.loads((path.parent / "manifest.json").read_bytes())
    if manifest.get("set_point_labels_used") != 0 or manifest.get("overlaps_after") != 0:
        raise ValueError("Missing clean provenance certification")
    entry = manifest["files"].get(path.name)
    if not entry or entry.get("sha256") != digest(path):
        raise ValueError("Uncertified or modified training file")
    result = validate(rows(path), unlabeled=unlabeled)
    if len(result) != entry["rows"] or not result:
        raise ValueError("Training count mismatch or empty file")
    return result


def training_data(gold: Path, pseudo: Path | None, *, include_s2: bool = True) -> list[Row]:
    """Use one verified gold intake and only its own teacher-generated pseudo-labels."""
    records = load_clean(gold)
    if any(r["_source"] not in TEACHER for r in records):
        raise ValueError("Gold training set contains non-gold records")
    if not include_s2:
        records = [r for r in records if r["_source"] not in GAP]
    if pseudo is not None:
        extra = load_clean(pseudo)
        meta = json.loads((pseudo.parent / "manifest.json").read_bytes())
        if meta.get("gold_sha256") != digest(gold) or any(r["_source"] != "pseudo_clean" for r in extra):
            raise ValueError("Mismatched pseudo-label provenance")
        intake = json.loads((gold.parent / "manifest.json").read_bytes())
        raw = [name for name, entry in intake["files"].items() if entry["sha256"] == meta.get("unlabeled_sha256")]
        if len(raw) != 1 or Path(raw[0]).name != raw[0] or len(set(meta.get("teachers", []))) != 2:
            raise ValueError("Missing audited production input or teacher pair")
        pool = {r["id"]: r["string"] for r in load_clean(gold.parent / raw[0], unlabeled=True)}
        if any(pool.get(r["id"]) != r["string"] for r in extra):
            raise ValueError("Pseudo-label outside the audited production pool")
        records.extend(extra)
    unique(records)
    return records
