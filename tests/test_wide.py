"""Tests for the opt-in candidate and feature helpers."""

import numpy as np

from s2aff._wide import Evidence, merge_sources


def test_merge_sources() -> None:
    main = [str(i) for i in range(100)]
    ids, values, bits = merge_sources([(main, [-0.1] * 100), (["child", "2"], [1.0, 0.5]), (["2", "full"], [0.8, 0.7])])
    assert len(ids) == len(set(ids)) == 100
    assert ids[:3] == ["child", "2", "full"]
    assert bits[:3] == [2, 7, 4]
    assert values[:3] == [1.0, 0.8, 0.7]
    assert set(main[:20]) <= set(ids)
    assert merge_sources([([], [])] * 3) == ([], [], [])


def test_evidence() -> None:
    records = {
        "a": {"relationships": [{"id": "b", "type": "Child"}]},
        "b": {"relationships": [{"id": "a", "type": "Parent"}]},
    }
    entries = {
        "a": {"names": ["blue university"], "acronyms": ["bu"], "country": ["gb"]},
        "b": {"names": ["red university", "university college"], "acronyms": [], "country": ["us"]},
    }
    evidence = Evidence(entries, records)
    x = evidence.features("Blue University, BU, England", ["b", "a"], 2)
    np.testing.assert_array_equal(x[1], [1, 0, 1, 15, 2, 0, 0, 2, 2])
    assert 0 < x[0, 2] < 0.5 and x[0, 6] == 1
    y = evidence.features("Red University, campus, suburb", ["a", "b"], 1)
    assert y[0, 5] == 1 and y[0, 4] == 0 and y[1, 1] == 0
    assert evidence.features("blue universitywide", ["a"], 1)[0, 3] == 0
    assert evidence.features("us", ["b"], 1)[0, 1] == 1
    assert evidence.features("", [], 0).shape == (0, 9)


def test_widen() -> None:
    """Direct identifiers bypass widening. Empty retrieval is legal."""
    from s2aff._wide import widen

    class Index:
        def get_candidates_from_main_affiliation_rust_batch(self, queries, addresses, early):
            assert queries == [["lab"], [], [], ["lab city"], ["identifier"], [""]]
            assert addresses == early == [[]] * 6
            return [["a"], [], [], ["a", "b"], ["wrong"], []], [[0.4], [], [], [0.3, 0.2], [1.0], []]

    direct = (["direct"], [1.0], [8])
    empty = ([], [], [])
    assert widen(
        Index(), [["lab"], [], []], ["lab city", "identifier", ""], [empty, direct, empty], [None, "direct", None]
    ) == [(["a", "b"], [0.4, 0.2], [6, 4]), direct, empty]
