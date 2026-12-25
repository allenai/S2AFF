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
RULE_AMP = "guard-v3/shared-amp"
RULES = (RULE, RULE_AMP)
_BREAK = re.compile(r"[,;\n\r|；，、()\[\]{}/\\@:]")
_LONG_NUMBER = re.compile(r"\d{4,}")
_POSSESSIVE = re.compile(r"(?<=\w)['’]s\b", re.IGNORECASE)
_THE = re.compile(r"^\s*the\s+", re.IGNORECASE)
_AMP = re.compile(r"\s*[&+＆]\s*")
_NON_WORD = re.compile(r"[^\w]+")
_COUNTRY = re.compile(r"^(.*?)\s*\(([^()]+)\)$")


def _key(text: str, *, amp: bool = False) -> str:
    folded = text.casefold()
    if amp:
        folded = _AMP.sub(" and ", folded)
    return " ".join(_NON_WORD.sub(" ", folded).split())


def abstains(text: str, names: frozenset[str], *, amp: bool = False) -> bool:
    """Match only a bare affiliation against the precomputed registry collisions."""
    bare = text.strip().strip(".").strip()
    if not bare or _BREAK.search(bare) or _LONG_NUMBER.search(bare):
        return False
    # Possessives affect only the length test. A leading "the" is optional on lookup
    # so shared ROR names that begin with "The" (e.g. "The Jane Goodall Institute") remain reachable.
    tokens = _key(_POSSESSIVE.sub("", bare)).split()
    if not 1 <= len(tokens) <= 9:
        return False
    forms = (_THE.sub("", bare), bare)
    if any(_key(f) in names for f in forms):
        return True
    return amp and any(_key(f, amp=True) in names for f in forms)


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


def collisions(records: Iterable[Row], overrides: dict[str, str], *, amp: bool = False) -> frozenset[str]:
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
            keys = {_key(name["value"])}
            if amp:
                keys.add(_key(name["value"], amp=True))
            for key in keys:
                if key:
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


def _read_overrides(path: Path) -> dict[str, str]:
    overrides = {}
    for raw in path.read_text(encoding="utf8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            family, main, *_ = line.split("\t")
            overrides[family.strip()] = main.strip()
    return overrides


def build_from_dump(
    root: Path,
    dump: Path,
    dump_sha256: str,
    companies: Path | None = None,
    *,
    amp: bool = False,
) -> Row:
    """Build ``shared_names.json`` directly from a ROR dump and optional company overrides."""
    import ijson

    if digest(dump) != dump_sha256:
        raise ValueError("ROR dump differs from the index release")
    overrides = _read_overrides(companies) if companies is not None else {}
    with dump.open("rb") as stream:
        names = collisions(ijson.items(stream, "item"), overrides, amp=amp)
    (root / FILE).write_text(json.dumps(sorted(names), ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    return {
        "rule": RULE_AMP if amp else RULE,
        "default": True,
        "dump_sha256": dump_sha256,
        "company_main_sha256": digest(companies) if companies is not None else None,
        "keys": len(names),
    }


def build(root: Path, bench: Path, release: Row, *, amp: bool = False) -> Row:
    """Add a deterministic lookup to a staged bundle and return its manifest entry."""
    dump = bench / "sources/ror" / f"{release['ror_version']}-ror-data.json"
    companies = bench / "analysis/convention/company_main.tsv"
    return build_from_dump(root, dump, release["dump_sha256"], companies, amp=amp)


def load(root: Path, metadata: Row, release: Row) -> frozenset[str]:
    """Check the policy against the nested release after file verification."""
    cm_sha = metadata.get("company_main_sha256") if isinstance(metadata, dict) else None
    if (
        not isinstance(metadata, dict)
        or metadata.get("rule") not in RULES
        or metadata.get("default") is not True
        or not isinstance(metadata.get("dump_sha256"), str)
        or metadata["dump_sha256"] != release.get("dump_sha256")
        or (cm_sha is not None and (not isinstance(cm_sha, str) or not re.fullmatch("[0-9a-f]{64}", cm_sha)))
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
