"""Query-conditioned, dynamically trimmed ROR cards with in-list relationship tags.

The reader packs the position and relationship tags separately from the 64-token body.

    [j] display | city, admin1, CC | type [| inactive] [| ACR1 | ACR2] [| name1 | name2] [| child of [k] ...]

* ``admin1`` (first-level subdivision) is left out when empty or equal to the city; ``type`` is the first ROR type,
  with ``funder`` used only when it is the record's only type; ``inactive`` is printed only for inactive records.
* Up to two acronyms: those the string contains as a word first, then ROR order; at most ``ACRONYM_CHARS`` long.
* Up to two other names, ranked by their match to the string: whole folded name inside the folded string (tier 3)
  over distinctive-token overlap (tier 2) over character 4-gram overlap (tier 1, for other scripts and typos).
  Only names with a match are kept; when none matches, the first Latin-script name of at most ``FALLBACK_CHARS``
  characters is kept instead.
* Relationship tags name the other cards of the same list that are the record's ROR parent, child or related record
  (``child of [k]``: card k is this record's parent). At most three, parents first, then children, then related,
  each by position.

The body (everything but the position label and the tags) depends only on the string and the record, so it is built
once per (string, record) pair; tags depend on the list and are added when a list is packed.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .io import rows, unique

MAX_ACRONYMS = 2
MAX_TAGS = 3
ACRONYM_CHARS = 15
FALLBACK_CHARS = 40
GRAM = 4


def _words(vocabulary: str) -> frozenset[str]:
    return frozenset(vocabulary.split())


# Common organization words count one fifth as much as distinctive words.
GENERIC = _words(
    """
    university universidad universidade universite universita universitat universiteit uniwersytet univerzita
    universitas univ institute institut instituto istituto institutet hospital hopital hospitais ospedale klinikum
    college school department dept faculty center centre centro centrum research national nacional nazionale
    medical medicine science sciences technology technological laboratory laboratories lab state academy foundation
    society association company ltd inc corporation group clinic clinical general federal royal international
    """
)
STOP = _words(
    """
    of the and for at in on de la le les du des del della di da do dos das der die das fur und y e et i a an van
    von zu al el au aux en
    """
)
TAG_WORDS = {"parents": "child of", "children": "parent of", "related": "related"}


def fold(text: str) -> str:
    """Fold case, accents and punctuation (same as ``cards_v2.fold``)."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text if not unicodedata.combining(ch)).split())


def latin(text: str) -> bool:
    """Whether every letter is Latin (basic, extended or Vietnamese additions)."""
    return all(ord(ch) < 0x250 or 0x1E00 <= ord(ch) <= 0x1EFF for ch in text if ch.isalpha())


def grams(text: str) -> set[str]:
    """Character 4-grams of a folded text without spaces (the whole text if shorter)."""
    t = text.replace(" ", "")
    if len(t) < GRAM:
        return {t} if t else set()
    return {t[i : i + GRAM] for i in range(len(t) - GRAM + 1)}


def weight(token: str) -> float:
    """Weight of one name token in overlap scoring."""
    if token in STOP:
        return 0.0
    if token in GENERIC:
        return 0.2
    return 1.0


@dataclass
class Query:
    """Folded views of one affiliation string."""

    text: str
    folded: str = field(init=False)
    padded: str = field(init=False)
    tokens: frozenset[str] = field(init=False)
    _grams: set[str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.folded = fold(self.text)
        self.padded = f" {self.folded} "
        self.tokens = frozenset(self.folded.split())

    @property
    def grams(self) -> set[str]:
        """Character 4-grams, computed on first use."""
        if self._grams is None:
            self._grams = grams(self.folded)
        return self._grams


@dataclass(frozen=True)
class Name:
    """One other name with its folded forms."""

    value: str
    folded: str
    needle: str
    whole: float
    distinctive: frozenset[str]
    generic: frozenset[str]
    total: float
    is_latin: bool

    @cached_property
    def grams(self) -> set[str]:
        """Materialize only for names that actually reach the cross-script check."""
        return grams(self.folded)


def prepare(value: str) -> Name | None:
    """Precompute only registry-dependent parts of the matching rule."""
    f = fold(value)
    if not f:
        return None
    tokens = frozenset(f.split())
    is_latin = latin(value)
    needle = (f" {f} " if is_latin else f) if len(f) >= 2 else ""
    return Name(
        value,
        f,
        needle,
        3.0 + min(len(f), 100) / 100,
        frozenset(t for t in tokens if weight(t) == 1),
        frozenset(t for t in tokens if weight(t) == 0.2),
        math.fsum(weight(t) for t in tokens),
        is_latin,
    )


def score(name: Name, q: Query, *, check_grams: bool = True) -> float:
    """Match one alias, preserving exact sums for stable ties between reordered names."""
    if name.needle and name.needle in (q.padded if name.is_latin else q.folded):
        return name.whole
    if not name.distinctive.isdisjoint(q.tokens):
        count = len(name.distinctive & q.tokens)
        generic = len(name.generic & q.tokens)
        credit = math.fsum([float(count)] + [0.2] * generic) if generic else count
        return 2.0 + credit / name.total
    if check_grams and (not name.is_latin or not q.text.isascii()):
        g = name.grams
        if len(g) >= 2:
            hit = len(g & q.grams)
            if hit >= 2 and hit / len(g) >= 0.34:
                return 1.0 + hit / len(g)
    return 0.0


def primary_type(types: list[str]) -> str:
    """First ROR type, with ``funder`` only when it is the only one."""
    for t in types:
        if t and t != "funder":
            return t
    return types[0] if types else ""


class Table:
    """The compact ROR table with prepared names, loaded once."""

    def __init__(self, path: Path, only: Iterable[str] | None = None) -> None:
        keep = set(only) if only is not None else None
        self.meta = unique(r for r in rows(path) if r["status"] != "withdrawn" and (keep is None or r["id"] in keep))
        if keep is not None and len(self.meta) != len(keep):
            raise ValueError(f"{len(keep) - len(self.meta)} records missing from {path}")
        self._names: dict[str, list[Name]] = {}
        self._acr: dict[str, list[tuple[str, str]]] = {}
        self._head: dict[str, str] = {}
        # Each record's relatives once, keyed by tag word.
        self.links: dict[str, dict[str, str]] = {}
        for rid, r in self.meta.items():
            links: dict[str, str] = {}
            for key in ("parents", "children", "related"):
                for other in r[key]:
                    links.setdefault(other, key)
            self.links[rid] = links

    def head(self, rid: str) -> str:
        """``display | city, admin1, CC | type [| inactive]``."""
        h = self._head.get(rid)
        if h is None:
            r = self.meta[rid]
            place = [r["city"]] if r["city"] else []
            if r["admin1"] and r["admin1"].casefold() != r["city"].casefold():
                place.append(r["admin1"])
            if r["cc"]:
                place.append(r["cc"])
            parts = [r["display"], ", ".join(place)]
            t = primary_type(r["types"])
            if t:
                parts.append(t)
            if r["status"] == "inactive":
                parts.append("inactive")
            h = " | ".join(p for p in parts if p)
            self._head[rid] = h
        return h

    def names(self, rid: str) -> list[Name]:
        """Prepared other names in table order."""
        got = self._names.get(rid)
        if got is None:
            got = [n for n in map(prepare, self.meta[rid]["names"]) if n is not None]
            self._names[rid] = got
        return got

    def acronyms(self, rid: str) -> list[tuple[str, str]]:
        """Short acronyms with their folded forms."""
        got = self._acr.get(rid)
        if got is None:
            got = [(a, fold(a)) for a in self.meta[rid]["acronyms"] if len(a) <= ACRONYM_CHARS and fold(a)]
            self._acr[rid] = got
        return got

    def body(self, rid: str, q: Query) -> str:
        """The card text for this string, without position label and tags."""
        parts = [self.head(rid)]
        acr = self.acronyms(rid)
        if len(acr) == 1:
            parts.append(acr[0][0])
        elif acr:
            ranked = sorted(acr, key=lambda a: f" {a[1]} " not in q.padded)
            parts.extend(a[0] for a in ranked[:MAX_ACRONYMS])
        # Maintain the first two best names in registry order. A gram match is
        # always <= 2 and cannot beat two token or whole-name matches.
        first = second = 0.0
        best = runner_up = fallback = None
        for name in self.names(rid):
            if fallback is None and name.is_latin and len(name.value) <= FALLBACK_CHARS:
                fallback = name.value
            value = score(name, q, check_grams=second < 2)
            if value > first:
                second, runner_up = first, best
                first, best = value, name.value
            elif value > second:
                second, runner_up = value, name.value
        if best is not None:
            parts.append(best)
            if runner_up is not None:
                parts.append(runner_up)
        elif fallback is not None:
            parts.append(fallback)
        return " | ".join(parts)

    def tags(self, ids: list[str]) -> list[list[tuple[str, int]]]:
        """Per card, the (tag word, 1-based position) of related cards in the same list, at most ``MAX_TAGS``."""
        pos = {rid: k for k, rid in enumerate(ids, 1)}
        order = {"parents": 0, "children": 1, "related": 2}
        out = []
        for rid in ids:
            links = self.links.get(rid, {})
            found = [(order[kind], pos[other], kind) for other, kind in links.items() if other in pos and other != rid]
            found.sort()
            out.append([(TAG_WORDS[kind], k) for _, k, kind in found[:MAX_TAGS]])
        return out


def render(table: Table, string: str, ids: list[str], numbered: bool = True) -> list[str]:
    """Full card texts of one list as the reader sees them (for inspection and tests; packing uses tokens)."""
    q = Query(string)
    cards = []
    for j, (rid, tags) in enumerate(zip(ids, table.tags(ids), strict=True), 1):
        text = table.body(rid, q) + "".join(f" | {word} [{k}]" for word, k in tags)
        cards.append(f"[{j}] {text}" if numbered else text)
    return cards


TAG_RE = re.compile(r" \| (child of|parent of|related) \[(\d+)\]")
