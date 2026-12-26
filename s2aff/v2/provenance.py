"""Hash-only exclusions across every development suite and the sealed S2 holdout."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from .io import Row, rows

SUITES = ("old_test", "t2_dev", "prod_dev", "s2_gap_dev")
COUNTS = {"old_test": 54616, "t2_dev": 3278, "prod_dev": 3000, "s2_gap_dev": 1817, "validation": 2271}
SEALED = "s2_test_sealed"
FOLLOWUP = "s2_followup_sealed"
CONTACT = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+", re.IGNORECASE)
S2_ID = re.compile(r"^(?:prod|s2orc)\d{4}:(\d+):")
T_ID = re.compile(r"T\d{6}")


def key(text: str) -> str:
    """Inventory key from build_merged_dataset."""
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def loose_key(text: str) -> str:
    """Omit contact strings, digits and single-letter tokens."""
    value = key(re.sub(r"\d+", " ", CONTACT.sub(" ", text)))
    return " ".join(t for t in value.split() if len(t) > 1)


def hashed(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf8")).digest()


def text_keys(text: str) -> Iterator[tuple[str, bytes]]:
    """Digest exact and normalized forms immediately. Empty normalizations never collide."""
    normalized = key(text)
    for name, value in (
        ("raw", text),
        ("key", normalized),
        ("loose_key", loose_key(text)),
        ("fold_v2", normalized.replace(" ", "")),
    ):
        if value:
            yield name, hashed(value)


class Holdouts:
    """Index only digests. Production string IDs can have several papers and spellings."""

    def __init__(self, occurrences: Iterable[Row]) -> None:
        self.papers: dict[str, set[bytes]] = defaultdict(set)
        for item in occurrences:
            if item.get("paper") in (None, "") or not item.get("string_id"):
                raise ValueError("Incomplete production paper metadata")
            self.papers[item["string_id"]].add(hashed(str(item["paper"])))
        self.index: dict[tuple[str, bytes], set[str]] = defaultdict(set)
        self.counts: dict[str, int] = {}

    def keys(self, row: Row) -> Iterator[tuple[str, bytes]]:
        yield from text_keys(row["string"])
        uid = row["id"]
        yield "id", hashed(uid)
        if match := S2_ID.match(uid):
            yield "paper_id", hashed(match[1])
        elif T_ID.fullmatch(uid):
            if uid not in self.papers:
                raise ValueError("Missing production paper provenance")
            for paper in self.papers[uid]:
                yield "paper_id", paper
        elif row.get("paper_id") is not None:
            yield "paper_id", hashed(str(row["paper_id"]))

    def add(self, name: str, data: Iterable[Row], expected: int) -> None:
        if name in self.counts or name in (SEALED, FOLLOWUP):
            raise ValueError("Duplicate or invalid holdout")
        ids = set()
        for r in data:
            if not r["id"] or r["id"] in ids or not r["string"]:
                raise ValueError(f"{name} invalid or duplicate holdout row")
            ids.add(r["id"])
            for item in self.keys(r):
                self.index[item].add(name)
        if len(ids) != expected:
            raise ValueError(f"{name} count or uniqueness mismatch")
        self.counts[name] = len(ids)

    def _add_blind(self, name: str, path: Path, expected: int) -> None:
        """Hash-only blind-input gate. Emit no text, labels, row identifiers or per-row hashes."""
        if name in self.counts:
            raise ValueError(f"Duplicate {name} audit")
        count = 0
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                match = S2_ID.match(row["id"])
                if not match or set(row) != {"id", "string"} or not row["string"]:
                    raise ValueError("Invalid blind input schema or missing paper ID")
                for item in text_keys(row["string"]):
                    self.index[item].add(name)
                self.index["paper_id", hashed(match[1])].add(name)
                count += 1
        if count != expected:
            raise ValueError(f"Incomplete {name} overlap audit")
        self.counts[name] = count

    def add_sealed(self, path: Path, expected: int = 29000) -> None:
        """The sealed 29k S2 test gate."""
        self._add_blind(SEALED, path, expected)

    def add_followup(self, path: Path, expected: int = 200000) -> None:
        """The sealed 200k S2 follow-up gate."""
        self._add_blind(FOLLOWUP, path, expected)

    def filter(self, data: Iterable[Row]) -> tuple[list[Row], Row]:
        """Exclude a row once, recording all reasons, with no identifying details."""
        kept = []
        reasons: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        papers = 0
        for row in data:
            hits = {(suite, kind) for kind, val in self.keys(row) for suite in self.index.get((kind, val), ())}
            if hits:
                sources[row.get("_source") or row.get("source") or "unknown"] += 1
                reasons.update(f"{suite}.{kind}" for suite, kind in hits)
                papers += any(kind == "paper_id" for _, kind in hits)
            else:
                kept.append(row)
        return kept, {
            "intake": len(kept) + sources.total(),
            "excluded": sources.total(),
            "paper_rows": papers,
            "after_paper_exclusion": len(kept) + sources.total() - papers,
            "other_exclusions": sources.total() - papers,
            "kept": len(kept),
            "by_source": dict(sources),
            "reasons": dict(sorted(reasons.items())),
        }

    @classmethod
    def from_bench(cls, root: Path, *, include_followup: bool = False) -> Holdouts:
        """Check all required suites with paper metadata from every production occurrence."""
        guard = cls(rows(root / "prod/train_pool/train_pool_v1.jsonl"))
        for name, count in COUNTS.items():
            path = root / ("prod/s2_gap/gold/dev_gold.jsonl" if name == "s2_gap_dev" else f"v2/data/{name}.jsonl")
            guard.add(name, rows(path), count)
        guard.add_sealed(root / "prod/s2_gap/test/all_inputs.jsonl")
        if include_followup:
            guard.add_followup(root / "prod/followup_s2/inputs.jsonl")
        return guard
