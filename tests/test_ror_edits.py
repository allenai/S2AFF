import json
from pathlib import Path

from s2aff.ror import RORIndex

REPO_ROOT = Path(__file__).resolve().parents[1]
ROR_EDITS_PATH = REPO_ROOT / "data" / "ror_edits.jsonl"
SIERRA_MEDICAL_ID = "https://ror.org/00nh2tw62"


def test_ror_edits_use_supported_actions():
    edits = [
        json.loads(line)
        for line in ROR_EDITS_PATH.read_text().splitlines()
        if line.strip()
    ]
    assert edits
    # s2aff/ror.py implements "append" and "remove" (not "add").
    assert {edit["action"] for edit in edits} <= {"append", "remove"}


def test_sierra_alias_removed_from_sierra_medical(tmp_path):
    # Sierra Medical Ltd. (United Kingdom) carries the bare alias "Sierra"
    # in ROR, which also matches the unrelated AI lab Sierra. The edit in
    # data/ror_edits.jsonl should drop that alias while keeping the
    # unambiguous "Sierra Medical" alias as a control.
    record = {
        "id": SIERRA_MEDICAL_ID,
        "name": "Sierra Medical Ltd. (United Kingdom)",
        "aliases": ["Sierra", "Sierra Medical"],
        "acronyms": [],
        "labels": [{"label": "Sierra Medical Ltd."}],
        "relationships": [],
        "addresses": [
            {
                "city": "Oakham",
                "state": None,
                "state_code": None,
                "country_geonames_id": 6252001,
            }
        ],
        "external_ids": {},
    }
    ror_path = tmp_path / "v0.0-2000-01-01-ror-data.json"
    ror_path.write_text(json.dumps([record]))
    country_path = tmp_path / "country_info.txt"
    country_path.write_text(
        "geonameid\tCountry\tISO\tISO3\tfips\n6252001\tUnited States\tUS\tUSA\tUS\n"
    )
    works_path = tmp_path / "works_counts.csv"
    works_path.write_text(f"ror,works_count\n{SIERRA_MEDICAL_ID},0\n")

    index = RORIndex(
        ror_data_path=str(ror_path),
        ror_edits_path=str(ROR_EDITS_PATH),
        country_info_path=str(country_path),
        works_counts_path=str(works_path),
        lazy_python_index=True,
    )

    assert index.ror_dict[SIERRA_MEDICAL_ID]["aliases"] == ["Sierra Medical"]
    assert SIERRA_MEDICAL_ID not in index.ror_name_direct_lookup.get("sierra", set())
    assert SIERRA_MEDICAL_ID in index.ror_name_direct_lookup["sierra medical"]
