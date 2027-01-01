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
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def rows(path: Path) -> Iterator[Row]:
    """Read UTF-8 JSONL objects."""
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
