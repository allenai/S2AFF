"""Query-conditioned cards and the frozen CJK translation table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from s2aff.v2 import qcards
from s2aff.v2.io import write_rows


def test_dynamic_cards(tmp_path):
    path = tmp_path / "rich.jsonl"
    record = {
        "id": "a",
        "display": "Alpine",
        "city": "Paris",
        "admin1": "Île-de-France",
        "cc": "FR",
        "types": ["funder", "education"],
        "status": "inactive",
        "acronyms": ["A1", "A2", "A3"],
        "names": ["Other Institute", "Alpine neige", "École Vincent", "北京医学院"],
        "parents": ["b"],
        "children": ["c"],
        "related": ["d", "e"],
    }
    write_rows(
        path,
        [
            record,
            *[dict(record, id=i, parents=[], children=[], related=[]) for i in "bcde"],
            dict(record, id="w", status="withdrawn"),
        ],
    )
    table = qcards.Table(path)
    assert "w" not in table.meta
    ids = ["a", "e", "d", "c", "b"]
    result = qcards.render(table, "A3 - Ecole Vincent, 北京医学院", ids)
    assert result[0] == (
        "[1] Alpine | Paris, Île-de-France, FR | education | inactive | École Vincent | A3 | A1"
        " | 北京医学院 | child of [5] | parent of [4] | related [2]"
    )
    assert table.body("a", qcards.Query("??")).endswith("Other Institute | A1 | A2")
    assert table.tags(["b", "a"])[1] == [("child of", 1)]
    assert qcards.primary_type(["funder"]) == "funder"
    assert qcards.primary_type([]) == ""
    with pytest.raises(ValueError, match="missing"):
        qcards.Table(path, only=["w"])


def test_frozen_cjk_mapping():
    # Canonical source/target pairs from the published 397-entry table.
    mapping = qcards._CJK_FOLD
    assert len(mapping) == 397
    pairs = "".join(chr(k) + mapping[k] for k in sorted(mapping))
    assert (
        hashlib.sha256(pairs.encode()).hexdigest() == "7697bc181c13eff7485b72d13ac2abd10e41c0e693ed2ffbb8a121990ff410f3"
    )


def test_qcards_v21_cjk_novel_tokens_and_order(tmp_path: Path) -> None:
    rich = tmp_path / "ror_rich.jsonl"
    rows = [
        {
            "id": "https://ror.org/00pd74e08",
            "display": "University of Münster",
            "names": ["Universität Münster", "Münster University", "Westfälische Wilhelms-Universität Münster"],
            "acronyms": ["UM"],
            "city": "Münster",
            "admin1": "North Rhine-Westphalia",
            "cc": "DE",
            "types": ["education"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        },
        {
            "id": "https://ror.org/03cjk0001",
            "display": "Ohara General Hospital",
            "names": ["hôpital Ohara", "大原総合病院"],
            "acronyms": [],
            "city": "Fukushima",
            "admin1": "",
            "cc": "JP",
            "types": ["healthcare"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        },
    ]
    rich.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    table = qcards.Table(rich)
    assert table.card_format == "qcards-v21"

    # Novel-token scoring promotes Westfaelische Wilhelms-Universitaet Muenster right after head
    b_de = table.body("https://ror.org/00pd74e08", qcards.Query("Westfälische Wilhelms-Universität Münster, Germany"))
    parts = b_de.split(" | ")
    assert parts[3] == "Westfälische Wilhelms-Universität Münster"

    # Kyujitai/Traditional, Shinjitai, and Simplified all fold canonically with zero identity entries
    b_jp = table.body("https://ror.org/03cjk0001", qcards.Query("大原綜合病院 福島県"))
    assert "大原総合病院" in b_jp
    assert not any(chr(k) == v for k, v in qcards._CJK_FOLD.items())
    for variants in ("澤沢泽", "濱浜滨", "澁渋涩", "繩縄绳"):
        assert len({qcards._fold_cjk(c) for c in variants}) == 1


def test_qcards_v21_same_script_zero_score_fallback_limit(tmp_path: Path) -> None:
    rich = tmp_path / "ror_rich.jsonl"
    long_ru = "Федеральное государственное бюджетное учреждение длинное название организации без совпадения"
    short_ru = "Короткое имя"
    rows = [
        {
            "id": "https://ror.org/01ru00001",
            "display": "Example Medical Center",
            "names": [long_ru, short_ru, "Example Clinical Institute"],
            "acronyms": [],
            "city": "Moscow",
            "admin1": "",
            "cc": "RU",
            "types": ["facility"],
            "status": "active",
            "parents": [],
            "children": [],
            "related": [],
        }
    ]
    rich.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    table = qcards.Table(rich)
    # Non-Latin query with zero overlap against Cyrillic aliases should pick short fallback (<=40 chars), not long_ru
    b = table.body("https://ror.org/01ru00001", qcards.Query("Example Clinical Institute, АБВГД"))
    assert short_ru in b
    assert long_ru not in b
