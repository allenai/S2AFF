"""Build the reader metadata, relationship graph and SPECTER3 passages from ROR v2."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import ijson

from s2aff import _withdrawn_successors

from .io import Row, rows, unique, write_rows
from .qcards import fold, latin

MAX_ACRONYMS = 3
MAX_NAMES = 16
DOMAIN = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}")


def domain(text: str) -> bool:
    """Whether an alias is a web domain such as ``cnrs.fr`` (written in lower case, no spaces)."""
    return text == text.lower() and DOMAIN.fullmatch(text) is not None


def names_for(record: Row, wiki: list[str]) -> tuple[str, list[str], list[str]]:
    """Deduplicate by folded text while retaining the pinned alias preference order."""
    names = record["names"]
    display = next(x["value"] for x in names if "ror_display" in x["types"])
    seen = {fold(display)}

    def distinct(values: Iterable[str]) -> list[str]:
        kept = []
        for value in values:
            normalized = fold(value)
            if normalized and normalized not in seen:
                seen.add(normalized)
                kept.append(value)
        return kept

    acronyms = distinct(x["value"] for x in names if "acronym" in x["types"])
    english = [x["value"] for x in names if "label" in x["types"] and x.get("lang") == "en"]
    aliases = [x["value"] for x in names if "alias" in x["types"] and not domain(x["value"])]
    labels = [x["value"] for x in names if "label" in x["types"] and x.get("lang") != "en"]
    other = distinct([*english, *aliases, *labels, *sorted(wiki, key=lambda x: not latin(x))])
    return display, acronyms, other


def render(record: Row, wiki: list[str]) -> tuple[Row, str]:
    """Render the reader record and dense passage from the same ordered names."""
    display, acronyms, other = names_for(record, wiki)
    loc = record["locations"][0]["geonames_details"] if record["locations"] else {}
    rel: dict[str, list[str]] = {"parent": [], "child": [], "related": []}
    for r in record.get("relationships", []):
        kind = r["type"].lower()
        if kind in rel and r["id"] not in rel[kind]:
            rel[kind].append(r["id"])
    meta = {
        "id": record["id"],
        "display": display,
        "city": loc.get("name") or "",
        "admin1": loc.get("country_subdivision_name") or "",
        "cc": loc.get("country_code") or "",
        "types": list(record.get("types") or []),
        "status": record["status"],
        "acronyms": acronyms[:MAX_ACRONYMS],
        "names": other,
        "parents": rel["parent"],
        "children": rel["child"],
        "related": rel["related"],
    }
    place = ", ".join(x for x in (loc.get("name"), loc.get("country_code")) if x)
    passage = " | ".join(filter(None, [display, place, *(acronyms + other)[:MAX_NAMES]]))
    return meta, passage


def ancestors(rid: str, parents: Mapping[str, list[str]]) -> list[str]:
    """Resolve all registry parents, tolerating cycles and missing targets."""
    seen = {rid}
    pending = list(parents.get(rid, []))
    while pending:
        node = pending.pop()
        if node not in seen and node in parents:
            seen.add(node)
            pending.extend(parents[node])
    seen.remove(rid)
    return sorted(seen)


def build(records: Iterable[Row], wiki: Mapping[str, list[str]], out: Path) -> dict[str, int]:
    """Build an ordered, withdrawn-free release in a staging directory.

    Use declared parents for the optional-ancestor mask. Repair missing reciprocal
    links for tags, which describe relationships anywhere in the displayed list.
    """
    meta: dict[str, Row] = {}
    passages: list[Row] = []
    statuses: dict[str, Row] = {}
    grid_ids: dict[str, set[str]] = {}
    for record in records:
        rid = record["id"]
        if not rid or rid in statuses:
            raise ValueError("Empty or duplicate ROR ID")
        status = record["status"]
        statuses[rid] = {"status": status}
        for external in record.get("external_ids", ()):
            if external["type"] == "grid":
                for code in external["all"]:
                    grid_ids.setdefault(code.lower(), set()).add(rid)
        if status == "withdrawn":
            statuses[rid]["relationships"] = record.get("relationships", [])
            continue
        if status not in {"active", "inactive"}:
            raise ValueError(f"Unexpected ROR status {status}")
        if not any("ror_display" in n["types"] for n in record["names"]):
            raise ValueError(f"Missing ROR display name for {rid}")
        aliases = wiki.get(rid, [])
        meta[rid], text = render(record, aliases)
        passages.append({"id": rid, "text": text})
    if not meta:
        raise ValueError("No usable ROR records")
    successors = _withdrawn_successors(statuses)
    grid = {}
    for code, ids in grid_ids.items():
        targets = {successors.get(rid, rid) for rid in ids}
        if len(targets) == 1:
            target = targets.pop()
            if target in meta:
                grid[code] = target
    relations = (("parents", "children"), ("children", "parents"), ("related", "related"))
    for rid, row in meta.items():
        for kind, _ in relations:
            row[kind] = [x for x in row[kind] if x in meta and x != rid]
    parents = {rid: r["parents"].copy() for rid, r in meta.items()}
    for rid, row in meta.items():
        for kind, inverse in relations:
            for other in row[kind]:
                if rid not in meta[other][inverse]:
                    meta[other][inverse].append(rid)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "ror_rich.jsonl", meta.values())
    write_rows(out / "passages.jsonl", passages)
    write_rows(
        out / "ror_meta.jsonl",
        ({"id": rid, "status": r["status"], "ancestors": ancestors(rid, parents)} for rid, r in meta.items()),
    )
    (out / "successors.json").write_text(json.dumps(successors, sort_keys=True) + "\n", encoding="utf8")
    (out / "grid.json").write_text(json.dumps(grid, sort_keys=True) + "\n", encoding="utf8")
    return {"indexed": len(meta), "withdrawn": len(statuses) - len(meta), "resolved": len(successors)}


def build_release(dump: Path, out: Path, wikidata: Path | None = None) -> dict[str, int]:
    """Stream an unpacked ROR release and optionally include the pinned alias supplement."""
    wiki = {} if wikidata is None else {rid: r["names"] for rid, r in unique(rows(wikidata), "ror_id").items()}
    with dump.open("rb") as stream:
        return build(ijson.items(stream, "item"), wiki, out)
