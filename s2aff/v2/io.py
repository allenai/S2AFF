"""Shared streaming I/O and coverage checks for local v2 artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

Row = dict[str, Any]


def digest(path: Path) -> str:
    """Hash a file without loading model weights into RAM."""
    check_input(path)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_input(path: Path) -> None:
    """Keep restricted data out of all ordinary training and prediction paths."""
    for item in (path, path.resolve()):
        if (
            item.name.lower() == "all_inputs.jsonl"
            or tuple(s.lower() for s in item.parts[-3:-1]) == ("s2_gap", "test")
            or tuple(s.lower() for s in item.parts[-2:]) == ("followup_s2", "inputs.jsonl")
        ):
            raise ValueError("Blind inputs are restricted to the overlap guard")
        if item.stem.lower() in {"t3_silver", "t4_silver", "set_point", "t2_rest", "t4_rest"}:
            raise ValueError("Set-point labels cannot be used for clean training")


def rows(path: Path) -> Iterator[Row]:
    """Read UTF-8 JSONL objects. Blind inputs belong only in the hash guard."""
    check_input(path)
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected JSON objects in {path}")
            yield row


def write_rows(path: Path, records: Iterable[Row]) -> int:
    """Publish a complete JSONL file, including a legitimate empty selection."""
    count = 0
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("w", encoding="utf8", newline="\n") as stream:
            for record in records:
                print(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=stream)
                count += 1
        staged.replace(path)
    return count


def unique(records: Iterable[Row], field: str = "id") -> dict[str, Row]:
    """Index by a nonempty string key, rejecting duplicate rows."""
    index = {}
    for row in records:
        key = row.get(field)
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"Missing or duplicate {field}")
        index[key] = row
    return index


def candidates(row: Row, minimum: int = 1) -> list[str]:
    """Check that each rank denotes one unique ROR record."""
    ids = row.get("candidates")
    if (
        not isinstance(ids, list)
        or len(ids) < minimum
        or any(not isinstance(c, str) or not c for c in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(f"Expected at least {minimum} distinct candidates")
    return ids


def rankings(paths: Iterable[Path]) -> dict[str, Row]:
    """Accept only ID-to-candidate mappings, rejecting label or provenance fields."""
    by_id = unique(row for path in paths for row in rows(path))
    if any(r.keys() != {"id", "candidates"} for r in by_id.values()):
        raise ValueError("List files must contain only IDs and candidate rankings")
    return by_id


def attach_lists(records: list[Row], path: Path, depth: int = 24) -> list[Row]:
    """Require exactly one ranked list for every row, preserving input order."""
    by_id = rankings([path])
    if unique(records).keys() != by_id.keys():
        raise ValueError(f"Candidate coverage differs from inputs in {path}")
    return [dict(r, candidates=candidates(by_id[r["id"]], depth)[:depth]) for r in records]
