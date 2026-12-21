"""Golden hashes from the v21_unified qcards and train.Inputs implementation."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import pytest
from s2aff.v2 import qcards
from s2aff.v2.io import attach_lists, rows, write_rows
from s2aff.v2.reader import MMBERT, QWEN, Builder, Inputs
from transformers import AutoTokenizer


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
        "[1] Alpine | Paris, Île-de-France, FR | education | inactive | A3 | A1"
        " | École Vincent | 北京医学院 | child of [5] | parent of [4] | related [2]"
    )
    assert table.body("a", qcards.Query("??")).endswith("A1 | A2 | Other Institute")
    assert table.tags(["b", "a"])[1] == [("child of", 1)]
    assert qcards.primary_type(["funder"]) == "funder"
    assert qcards.primary_type([]) == ""
    with pytest.raises(ValueError, match="missing"):
        qcards.Table(path, only=["w"])


def test_reordered_aliases_retain_registry_tie_order():
    query = qcards.Query("University of Applied Sciences")
    names = ("Stuttgart University of Applied Sciences", "University of Applied Sciences Stuttgart")
    scores = []
    for name in names:
        prepared = qcards.prepare(name)
        assert prepared is not None
        scores.append(qcards.score(prepared, query))
    assert scores[0] == scores[1] > 0


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


@pytest.mark.parametrize(
    ("model", "snapshot", "depth", "card_hash", "packed_hash"),
    [
        (
            MMBERT,
            "mmBERT-base",
            8,
            "b6d77059faceb10fd630fbc07de65b1a1ec0343dc153fc31cecaf30dfbb5299b",
            "46a7e0322efbd2ce467a32aa07d7f01eb4c9e0bb2a7aeadfbef2fecfe15b518a",
        ),
        (
            QWEN,
            "Qwen3-1.7B-Base",
            12,
            "09c1002abe7b5e770b39fa4e7a3ead703bcc76b001d789f274a1e0ad421f05af",
            "5d340ae0146b358fe54bd5a35cb73a19831d8edae799f41ada797878341f6011",
        ),
    ],
)
@pytest.mark.integration
def test_reference_100(model, snapshot, depth, card_hash, packed_hash):
    """Compare every rendered UTF-8 byte, token ID and readout offset on the same 100 IDs."""
    if not os.getenv("S2AFF_BENCH"):
        pytest.skip("Set S2AFF_BENCH and S2AFF_SNAPSHOTS for private reference parity")
    bench = Path(os.environ["S2AFF_BENCH"])
    base = bench / "exp_neon/v21_unified"
    records = attach_lists(
        list(rows(bench / "v2/data/t2_dev.jsonl")), base / "lists/specter3b4_wdx/t2_dev.jsonl", depth
    )
    sample = random.Random(0).sample(records, 100)
    assert fingerprint([r["id"] for r in sample]) == "8bda51aad9c68dd839a01c4a67abb074433ef127ea30c5c7a1aeeefa84a386bd"
    only = {rid for r in sample for rid in r["candidates"] + r["required"]}
    table = qcards.Table(base / "ror_rich.jsonl", only=only)
    texts = [qcards.render(table, r["string"], r["candidates"]) for r in sample]
    assert fingerprint(texts) == card_hash
    tok = AutoTokenizer.from_pretrained(Path(os.environ["S2AFF_SNAPSHOTS"]) / snapshot, local_files_only=True)
    inputs = Inputs(Builder(model, tok, table), sample)
    packed = [inputs.pack(i) for i in range(100)]
    assert fingerprint([(p.tokens, p.ends) for p in packed]) == packed_hash
