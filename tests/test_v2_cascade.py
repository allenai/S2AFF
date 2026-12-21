"""Exercise the same routing with live readers and independently computed offline scores."""

from __future__ import annotations

import json

import pytest
from s2aff.v2.cascade import PRESETS, Cascade, Prediction, average, offline


class Lookup:
    def search(self, texts, k, *, rr):
        assert rr
        return [[f"ror-{i}" for i in range(k)] for _ in texts]


class Classifier:
    def __init__(self, stage):
        self.stage = stage
        self.calls = []

    def score(self, texts, lists):
        self.calls.extend(texts)
        assert all(len(ids) == (8 if self.stage == 0 else 12) for ids in lists)
        if self.stage == 0:
            return [[{"maybe": 0.5, "none": 0.02, "certain": 0.98}[text], *([0.01] * 7)] for text in texts]
        return [[0.7 if self.stage == 1 else 0.1, *([0.01] * 9), 0.5, 0.25] for _ in texts]


@pytest.mark.parametrize("preset", PRESETS)
def test_live_matches_offline_and_batch_one(preset):
    texts = ["maybe", "none", "certain", "maybe"]
    fast, q1, q2 = [Classifier(i) for i in range(3)]
    pipe = Cascade(Lookup(), fast, [q1, q2], preset=preset)
    answers = pipe.predict(texts)
    assert fast.calls == ([] if preset == "single_qwen" else texts)
    routed = ["maybe", "maybe"]
    assert q1.calls == (texts if preset == "single_qwen" else [] if preset == "fast" else routed)
    assert q2.calls == (routed if preset == "accurate" else [])
    ids = Lookup().search(texts, 12, rr=True)
    fast_scores = Classifier(0).score(texts, [c[:8] for c in ids])
    slow_scores = [Classifier(i).score(texts, ids) for i in (1, 2)]
    replay = [
        offline(preset, Prediction(c[:8], fast_scores[i]), [Prediction(c, v[i]) for v in slow_scores])
        for i, c in enumerate(ids)
    ]
    assert answers == replay
    assert answers == [pipe.predict([text])[0] for text in texts]
    assert pipe.predict([]) == []
    assert (
        answers[0].answer
        == {
            "fast": ["ror-0"],
            "balanced": ["ror-0", "ror-10"],
            "accurate": ["ror-10"],
            "single_qwen": ["ror-0", "ror-10"],
        }[preset]
    )
    assert answers[1].answer == (["ror-0", "ror-10"] if preset == "single_qwen" else [])
    assert [p.routed for p in answers] == (
        [True, False, False, True] if preset in ("balanced", "accurate") else [False] * 4
    )


def test_balanced_default_and_validation():
    q = Classifier(1)
    assert Cascade(Lookup(), Classifier(0), [q]).preset == "balanced"
    with pytest.raises(ValueError, match="distinct"):
        Cascade(Lookup(), Classifier(0), [q, q], preset="accurate")
    with pytest.raises(ValueError, match="Unknown"):
        Cascade(Lookup(), None, preset="unknown")
    with pytest.raises(ValueError, match="aligned"):
        average([Prediction(["a"], [0.5]), Prediction(["b"], [0.6])])
    with pytest.raises(ValueError, match="Invalid"):
        Prediction(["a"], [float("nan")])
    assert Prediction(["a", "b"], [0.02, 0.98]).uncertain is False
    assert Prediction(["a", "b"], [0.02001, 0.97999]).uncertain
    fast = Prediction([str(i) for i in range(8)], [0.0] * 8)
    wrong = Prediction([str(i + 1) for i in range(12)], [0.0] * 12)
    with pytest.raises(ValueError, match="different retrieval"):
        offline("balanced", fast, [wrong])
    for invalid in json.loads('[[true], ["0.9"], [1.1]]'):
        with pytest.raises(ValueError):
            Prediction(["x"], invalid)
