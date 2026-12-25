"""The serving guard is exclusively the shared-name rule, including the company exemption."""

from __future__ import annotations

import json
import shutil

import pytest
from s2aff import S2AFFV2
from s2aff.timo.interface_v2 import Instance, Predictor, PredictorConfig
from s2aff.v2 import _bundle, shared_names
from s2aff.v2 import eval as evaluation
from s2aff.v2.io import Row, digest, write_rows
from v2_fixtures import VERSION, write_manifest


def record(
    rid: str, display: str, *aliases: str, company: bool = False, relations: tuple[tuple[str, str], ...] = ()
) -> Row:
    return {
        "id": rid,
        "status": "active",
        "types": ["company"] if company else [],
        "names": [
            {"value": display, "types": ["ror_display"]},
            *({"value": alias, "types": ["alias"]} for alias in aliases),
        ],
        "relationships": [{"id": other, "type": kind} for other, kind in relations],
    }


def test_related_component_is_induced_on_active_exact_matches_only():
    records = [
        record("a", "East", "ABC", "The Lab", "shared", "East", relations=(("b", "Related"),)),
        record("b", "West", "ABC", relations=(("c", "child"),)),
        record("c", "South", "abc", "THE LAB", "shared", relations=(("d", "successor"),)),
        record("d", "South"),
        dict(record("inactive", "West", "East"), status="inactive"),
    ]
    keys = shared_names.collisions(records, {})
    assert keys == {"the lab", "shared", "south"}
    assert shared_names.abstains("The Lab", keys)
    assert not shared_names.abstains("Lab", keys)
    assert not shared_names.abstains("University of Education", keys)


def test_amp_normalization_is_additive_and_versioned():
    records = [
        record("a", "Lahey Hospital & Medical Center"),
        record("b", "Lahey Hospital and Medical Center"),
        record("c", "GNP+"),
        record("d", "GNP"),
    ]
    base = shared_names.collisions(records, {})
    assert base == {"gnp"}
    assert not shared_names.abstains("Lahey Hospital & Medical Center", base)
    amp_keys = shared_names.collisions(records, {}, amp=True)
    assert amp_keys == {"gnp", "lahey hospital and medical center"}
    assert shared_names.abstains("Lahey Hospital & Medical Center", amp_keys, amp=True)
    assert shared_names.abstains("Lahey Hospital and Medical Center", amp_keys, amp=True)
    assert shared_names.abstains("GNP+", amp_keys, amp=True)


def test_company_main_override_and_parent_exemptions():
    records = [
        record("a", "A & B (US)", "AB", company=True, relations=(("hq", "parent"),)),
        record("b", "A + B (GB)", "AB", company=True),
        record("hq", "A-and-B", "AB"),
        record("c", "Delphi Automotive (US)", "Delphi Automotive", "DA", company=True),
        record("d", "Delphi Automotive (FR)", "Delphi Automotive", "DA", company=True),
        record("main", "Aptiv", "DA"),
        record("other", "DA"),
    ]
    assert shared_names.collisions(records, {}) == {"delphi automotive", "da"}
    assert shared_names.collisions(records, {"delphi automotive": "gone"}) == {"delphi automotive", "da"}
    assert shared_names.collisions(records, {"delphi automotive": "main"}) == {"da"}
    assert not shared_names.collisions(records[:-1], {"delphi automotive": "main"})
    records.append(record("hq2", "A and B"))
    records[1]["relationships"].append({"id": "hq2", "type": "parent"})
    assert "ab" in shared_names.collisions(records, {})


def test_bare_segment_token_and_lookup_boundaries():
    keys = frozenset({"strasse", "a b", "the c d", "abc 1234", "a b c d e f g h i", "king s a b c d e f g h"})
    for text in (
        " .The Straße. ",
        "A—B",
        "The A B",
        "The C D",
        " .the C—D. ",
        "A B C D E F G H I",
        "King’s A B C D E F G H",
    ):
        assert shared_names.abstains(text, keys)
    for text in (" ", "...", "C D", "The A B C D E F G H I", "King A B C D E F G H", "abc 1234", "a b town"):
        assert not shared_names.abstains(text, keys)
    for separator in ",;\n\r|；，、()[]{}/\\@:":
        assert not shared_names.abstains(f"a{separator}b", keys)


@pytest.fixture
def guarded(bundle, tmp_path):
    root = shutil.copytree(bundle, tmp_path / "guarded")
    (tmp_path / "sources/ror").mkdir(parents=True)
    filename = f"{VERSION}-ror-data.json"
    shutil.copyfile(bundle.parent / filename, tmp_path / "sources/ror" / filename)
    (tmp_path / "analysis/convention").mkdir(parents=True)
    (tmp_path / "analysis/convention/company_main.tsv").write_text("# comment\nacme\tmain\tnote\n")
    release = _bundle.read_json(root / "registry/manifest.json")
    meta = shared_names.build(root, tmp_path, release)
    write_manifest(root, shared_name_guard=meta)
    return root


def test_timo_default_and_disable(guarded, monkeypatch):
    for value in (None, "false", "true"):
        if value is not None:
            monkeypatch.setenv("S2AFF_V2_SHARED_NAME_GUARD", value)
        predictor = Predictor(PredictorConfig(device="cpu"), str(guarded))
        try:
            masked, context = predictor.predict_batch([Instance(raw_affiliation=s) for s in ("SCU", "SCU, Paris")])
            assert masked.routed and bool(masked.ror_ids) == bool(masked.probabilities) == (value == "false")
            assert context.ror_ids
        finally:
            predictor.close()


def test_guard_cannot_be_silently_lost_or_corrupted(guarded, bundle):
    with pytest.raises(ValueError, match="Missing shared-name"):
        S2AFFV2.from_pretrained(bundle, shared_name_guard=True)
    root = guarded
    manifest = _bundle.read_json(root / "manifest.json")
    meta = manifest["shared_name_guard"]
    write_manifest(root)
    with pytest.raises(ValueError, match="Missing shared-name"):
        S2AFFV2.from_pretrained(root)
    for change in ({"dump_sha256": "0" * 64}, {"rule": "generic"}, {"default": False}, {"keys": 2}):
        write_manifest(root, shared_name_guard=meta | change)
        with pytest.raises(ValueError, match="shared-name"):
            S2AFFV2.from_pretrained(root, shared_name_guard=False)
    write_manifest(root, shared_name_guard=meta)
    index = root / shared_names.FILE
    index.write_text(json.dumps(["SCU"]))
    with pytest.raises(ValueError, match="SHA-256"):
        S2AFFV2.from_pretrained(root, shared_name_guard=False)
    write_manifest(root, shared_name_guard=meta)
    with pytest.raises(ValueError, match="shared-name guard index"):
        S2AFFV2.from_pretrained(root)
    index.unlink()
    with pytest.raises(ValueError, match="bundle files"):
        S2AFFV2.from_pretrained(root)


def test_validation_extension_is_pinned_disjoint_and_empty_only(tmp_path, monkeypatch):
    base = tmp_path / "v2/data/validation.jsonl"
    base.parent.mkdir(parents=True)
    write_rows(base, [{"id": "orig", "string": "Original"}])
    moved = tmp_path / "gold/test29k/shared_rule/labels_shared_rule_moved.jsonl"
    moved.parent.mkdir(parents=True)
    row = {"row_id": "new", "string": "SCU", "required": [], "optional": [], "former": [], "abstain": ["a", "b"]}
    monkeypatch.setitem(evaluation.COUNTS, "validation", 1)
    monkeypatch.setattr(evaluation, "MOVED_COUNT", 1)
    write_rows(moved, [row])
    with pytest.raises(ValueError, match="SHA-256"):
        evaluation.inputs(tmp_path, "validation")
    monkeypatch.setattr(evaluation, "MOVED_SHA256", digest(moved))
    validation = evaluation.inputs(tmp_path, "validation")
    assert [r["id"] for r in validation] == ["orig", "new"]
    assert validation[-1] == {
        "id": "new",
        "string": "SCU",
        "required": [],
        "optional": [],
        "former": [],
        "promoted": [],
    }
    for change in ({"row_id": "orig"}, {"required": ["a"]}, {"optional": ["a"]}, {"abstain": []}):
        write_rows(moved, [row | change])
        monkeypatch.setattr(evaluation, "MOVED_SHA256", digest(moved))
        with pytest.raises(ValueError):
            evaluation.inputs(tmp_path, "validation")
