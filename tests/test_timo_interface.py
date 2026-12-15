import pytest

interface = pytest.importorskip("s2aff.timo.interface", exc_type=ImportError)


def _raw(candidates, scores):
    return {
        "stage2_candidates": candidates,
        "stage2_scores": scores,
        "top_candidate_display_name": "Org A" if candidates else "",
        "main_from_ner": ["Main"],
        "child_from_ner": [],
        "address_from_ner": [],
        "ror_version": "v2.15-2026-10-20",
    }


def test_match_carries_ror_version():
    p = interface.Predictor.convert_raw_prediction_to_Prediction(_raw(["https://ror.org/a"], [0.9]))
    assert (p.ror_id, p.score, p.ror_version) == ("https://ror.org/a", 0.9, "v2.15-2026-10-20")


def test_empty_result_carries_ror_version():
    p = interface.Predictor.convert_raw_prediction_to_Prediction(_raw([], []))
    assert (p.ror_id, p.ror_version) == ("", "v2.15-2026-10-20")
