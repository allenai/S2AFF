"""Opt-in retrieval for development rankers. The shipped pipeline is unchanged."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np


def merge_sources(
    sources: list[tuple[list[str], list[float]]], limit: int = 100
) -> tuple[list[str], list[float], list[int]]:
    """Merge MAIN, CHILD and full-text top lists, returning membership bits 1/2/4.

    Preserve early and address-reinserted MAIN entries by reserving the first
    twenty MAIN positions. Fill remaining slots by maximum score, using source
    order then retrieval order to break ties. Rank the union by maximum score.
    """
    best: dict[str, float] = {}
    bits: dict[str, int] = {}
    for i, (ids, scores) in enumerate(sources):
        for rid, score in zip(ids[:limit], scores[:limit], strict=True):
            bits[rid] = bits.get(rid, 0) | (1 << i)
            best[rid] = max(best.get(rid, score), score)
    ranked = sorted(best, key=best.__getitem__, reverse=True)
    keep = set(sources[0][0][: min(20, limit)])
    for rid in ranked:
        if len(keep) >= limit:
            break
        keep.add(rid)
    ids = [rid for rid in ranked if rid in keep]
    return ids, [best[rid] for rid in ids], [bits[rid] for rid in ids]


GROUPS = {
    "country": ["country_long", "country_short"],
    "name": ["idf_coverage", "exact_name_chars", "exact_acronym_chars"],
    "context": ["parent_of_exact", "child_of_exact", "retrieval_rank", "main_count"],
}
ALIASES = {
    "us": ["united states", "usa", "u s a", "u s", "america"],
    "gb": ["uk", "u k", "britain", "great britain", "england", "scotland", "wales", "northern ireland"],
    "cn": ["prc", "p r china", "pr china", "peoples republic of china"],
    "kr": ["korea", "south korea", "republic of korea"],
    "ru": ["russia"],
    "de": ["deutschland"],
    "it": ["italia"],
    "es": ["espana"],
    "br": ["brasil"],
    "nl": ["holland", "nederland"],
    "tr": ["turkiye", "turkey"],
}


def words(text: str) -> str:
    """Normalize punctuation without allowing substring matches."""
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


class Evidence:
    """Precompute immutable name weights and relationship edges from ROR alone."""

    def __init__(self, entries: dict[str, Any], records: dict[str, Any]):
        count: Counter[str] = Counter()
        names = {rid: [s for name in e["names"] if (s := words(name))] for rid, e in entries.items()}
        for group in names.values():
            for name in group:
                count.update(set(name.split()))
        size = sum(map(len, names.values()))
        idf = {w: math.log((size + 1) / (n + 1)) + 1 for w, n in count.items()}
        self.data = {}
        for rid, entry in entries.items():
            weighted = []
            for name in names[rid]:
                tokens = sorted(set(name.split()))
                total = sum(idf[w] for w in tokens)
                weighted.append((" " + name + " ", [(w, idf[w] / total) for w in tokens]))
            acronyms = [" " + s + " " for a in entry["acronyms"] if (s := words(a))]
            countries = {words(c) for c in entry["country"]} - {""}
            for code in list(countries):
                countries.update(ALIASES.get(code, []))
            links = records[rid].get("relationships") or []
            children, parents = [{r["id"] for r in links if r["type"].lower() == kind} for kind in ("child", "parent")]
            self.data[rid] = weighted, acronyms, countries, children, parents

    def features(self, query: str, candidates: list[str], main_count: int) -> np.ndarray:
        """Compute country, lexical and candidate context features in GROUPS order."""
        text = " " + words(query) + " "
        tokens = set(text.split())
        out = np.zeros((len(candidates), 9), np.float32)
        exact = set()
        for i, rid in enumerate(candidates):
            names, acronyms, countries, _, _ = self.data.get(rid, ([], [], [], None, None))
            for country in countries:
                if " " + country + " " in text:
                    out[i, int(len(country) <= 3)] = 1
            coverage = length = 0
            for name, weights in names:
                if name in text:
                    length = max(length, len(name) - 2)
                    coverage = 1
                    exact.add(rid)
                elif not length:
                    coverage = max(coverage, sum(weight for token, weight in weights if token in tokens))
            out[i, 2:5] = coverage, length, max((len(a) - 2 for a in acronyms if a in text), default=0)
            out[i, 7:] = i + 1, main_count
        if exact:
            for i, rid in enumerate(candidates):
                if rid in self.data:
                    children, parents = self.data[rid][-2:]
                    out[i, 5:7] = bool(children & exact), bool(parents & exact)
        return out


Pool = tuple[list[str], list[float], list[int]]


def widen(
    index: Any, child: list[list[str]], queries: list[str], base: list[Pool], extracted: list[str | None]
) -> list[Pool]:
    """Add independent unfiltered CHILD and whole-string searches to address-filtered MAIN."""
    search = index.get_candidates_from_main_affiliation_rust_batch
    extra = child + [[q] for q in queries]
    more, scores = search(extra, [[] for _ in extra], [[] for _ in extra])
    n = len(queries)
    return [
        base[i] if extracted[i] else merge_sources([base[i][:2], (more[i], scores[i]), (more[n + i], scores[n + i])])
        for i in range(n)
    ]
