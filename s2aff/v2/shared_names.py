"""Compile and apply the shared-name branch of abstain_guard_v3, including Rule 9."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .io import Row, digest

FILE = "shared_names.json"
RULE = "guard-v3/shared"
_BREAK = re.compile(r"[,;\n\r|；，、()\[\]{}/\\@:]")
_LONG_NUMBER = re.compile(r"\d{4,}")
_POSSESSIVE = re.compile(r"(?<=\w)['’]s\b", re.IGNORECASE)
_THE = re.compile(r"^\s*the\s+", re.IGNORECASE)
_NON_WORD = re.compile(r"[^\w]+")
_COUNTRY = re.compile(r"^(.*?)\s*\(([^()]+)\)$")


def _key(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.casefold()).split())


def abstains(text: str, names: frozenset[str]) -> bool:
    """Match only a bare affiliation against the precomputed registry collisions."""
    bare = text.strip().strip(".").strip()
    if not bare or _BREAK.search(bare) or _LONG_NUMBER.search(bare):
        return False
    # Possessives affect only the length test. A leading "the" is optional on lookup
    # so shared ROR names that begin with "The" (e.g. "The Jane Goodall Institute") remain reachable.
    tokens = _key(_POSSESSIVE.sub("", bare)).split()
    return 1 <= len(tokens) <= 9 and (_key(_THE.sub("", bare)) in names or _key(bare) in names)


def _company(text: str) -> str:
    suffix = _COUNTRY.match(text.strip())
    base = suffix.group(1) if suffix else text
    return _key(base.replace("&", " and ").replace("+", " and "))


def _company_mains(
    families: dict[str, list[str]],
    parents: dict[str, set[str]],
    names: dict[str, set[str]],
    overrides: dict[str, str],
) -> dict[str, str]:
    mains = {}
    for family, members in families.items():
        main = overrides.get(family)
        if main is None or main not in names:
            if len(members) < 2:
                continue
            choices = {
                parent
                for rid in members
                for parent in parents.get(rid, ())
                if parent in names and family in names[parent]
            }
            if len(choices) != 1:
                continue
            main = choices.pop()
        mains.update(dict.fromkeys(members, main))
        mains[main] = main
    return mains


def _unrelated(hits: set[str], edges: dict[str, set[str]]) -> bool:
    # Only matching records may connect two hits. Off-name intermediaries do not count.
    remaining = hits.copy()
    stack = [remaining.pop()]
    while stack and remaining:
        neighbors = remaining.intersection(edges.get(stack.pop(), ()))
        remaining.difference_update(neighbors)
        stack.extend(neighbors)
    return bool(remaining)


def collisions(records: Iterable[Row], overrides: dict[str, str]) -> frozenset[str]:
    """Build normalized shared keys from active native ROR names, including acronyms."""
    hits: dict[str, set[str]] = defaultdict(set)
    edges: dict[str, set[str]] = defaultdict(set)
    parents: dict[str, set[str]] = defaultdict(set)
    families: dict[str, list[str]] = defaultdict(list)
    names: dict[str, set[str]] = {}
    for record in records:
        if record["status"] != "active":
            continue
        rid = record["id"]
        if rid in names:
            raise ValueError(f"Duplicate active ROR ID: {rid}")
        names[rid] = {_company(n["value"]) for n in record["names"]}
        if "company" in record.get("types", []):
            display = next(n["value"] for n in record["names"] if "ror_display" in n["types"])
            families[_company(display)].append(rid)
        for name in record["names"]:
            if key := _key(name["value"]):
                hits[key].add(rid)
        for rel in record.get("relationships", []):
            kind = rel["type"].lower()
            if kind in ("parent", "child", "related"):
                other = rel["id"]
                edges[rid].add(other)
                edges[other].add(rid)
                if kind == "parent":
                    parents[rid].add(other)

    mains = _company_mains(families, parents, names, overrides)
    return frozenset(
        key
        for key, ids in hits.items()
        if len(ids) > 1 and _unrelated(ids, edges) and len({mains.get(i, i) for i in ids}) > 1
    )


def build(root: Path, bench: Path, release: Row) -> Row:
    """Add a deterministic lookup to a staged bundle and return its manifest entry."""
    import ijson

    dump = bench / "sources/ror" / f"{release['ror_version']}-ror-data.json"
    if digest(dump) != release["dump_sha256"]:
        raise ValueError("ROR dump differs from the index release")
    companies = bench / "analysis/convention/company_main.tsv"
    overrides = {}
    for raw in companies.read_text(encoding="utf8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            family, main, *_ = line.split("\t")
            overrides[family.strip()] = main.strip()
    with dump.open("rb") as stream:
        names = collisions(ijson.items(stream, "item"), overrides)
    (root / FILE).write_text(json.dumps(sorted(names), ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    return {
        "rule": RULE,
        "default": True,
        "dump_sha256": release["dump_sha256"],
        "company_main_sha256": digest(companies),
        "keys": len(names),
    }


def load(root: Path, metadata: Row, release: Row) -> frozenset[str]:
    """Check the policy against the nested release after file verification."""
    if (
        not isinstance(metadata, dict)
        or metadata.get("rule") != RULE
        or metadata.get("default") is not True
        or not isinstance(metadata.get("dump_sha256"), str)
        or metadata["dump_sha256"] != release.get("dump_sha256")
        or not isinstance(metadata.get("company_main_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", metadata["company_main_sha256"])
        or type(metadata.get("keys")) is not int
    ):
        raise ValueError("Invalid shared-name guard metadata")
    keys = json.loads((root / FILE).read_bytes())
    if (
        not isinstance(keys, list)
        or len(keys) != metadata["keys"]
        or any(not isinstance(k, str) or not k or _key(k) != k for k in keys)
        or keys != sorted(set(keys))
    ):
        raise ValueError("Invalid shared-name guard index")
    return frozenset(keys)
