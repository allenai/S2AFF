"""Exercise the same routing with live readers and independently computed offline scores."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import pytest
from s2aff.v2 import cascade
from s2aff.v2.cascade import (
    FAST_K,
    PRESETS,
    QWEN_COUNTS,
    QWEN_K,
    Cascade,
    Prediction,
    average,
    blend_routed,
    is_uncertain,
    validate_routed_blend_weight,
    validate_routing_sharpen,
    validate_second_reader_band,
)


def test_blend_clamps_saturated_probabilities_before_recovering_logits():
    fast = Prediction(["a", "b"], [1 / (1 + math.exp(-15)), 0.5])
    first = Prediction(["a", "b"], [1 / (1 + math.exp(4)), 0.5], routed=True)
    result = blend_routed(first, fast, 0.25)
    assert result.probabilities[0] == pytest.approx(0.4695947785)
    assert result.answer == ["b"]


def offline(
    preset: str,
    fast: Prediction | None,
    qwen: Sequence[Prediction],
    *,
    routed_blend_weight: float = 0.0,
    routing_sharpen: float = 1.0,
    second_reader_band: tuple[float, float] = (0.1, 0.9),
) -> Prediction:
    """Replay a cascade from already-scored vectors for one affiliation."""
    if preset not in PRESETS:
        raise ValueError("Unknown preset")
    w = validate_routed_blend_weight(routed_blend_weight)
    a = validate_routing_sharpen(routing_sharpen)
    band2 = validate_second_reader_band(second_reader_band)
    if qwen and (
        any(m.candidates != qwen[0].candidates for m in qwen)
        or (fast and qwen[0].candidates[:FAST_K] != fast.candidates)
    ):
        raise ValueError("Reference readers used different retrieval lists")
    if fast is None or len(fast.candidates) != FAST_K:
        raise ValueError("Expected mmBERT at K=8")
    if preset == "fast" or not is_uncertain(fast, a):
        return fast
    n = QWEN_COUNTS[preset]
    if len(qwen) < n or len(qwen[0].candidates) != QWEN_K:
        raise ValueError("Missing Qwen predictions at K=12")
    if n == 2:
        lo, hi = band2
        if not any(lo < p < hi for p in qwen[0].probabilities):
            return blend_routed(Prediction(qwen[0].candidates, qwen[0].probabilities, routed=True), fast, w)
    return blend_routed(average(qwen[:n], routed=True), fast, w)


class Lookup:
    def search(self, texts, k, *, rr):
        assert rr
        return [[f"ror-{i}" for i in range(k)] for _ in texts]


class Classifier:
    def __init__(self, stage):
        self.stage = stage
        self.calls = []

    def score(self, texts, lists, cards=None):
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
    assert fast.calls == texts
    routed = ["maybe", "maybe"]
    assert q1.calls == ([] if preset == "fast" else routed)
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
        }[preset]
    )
    assert answers[1].answer == []
    assert [p.routed for p in answers] == (
        [True, False, False, True] if preset in ("balanced", "accurate") else [False] * 4
    )


def test_balanced_default_and_validation():
    assert PRESETS == ("fast", "balanced", "accurate")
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


def test_routing_sharpen_and_blend_parity() -> None:
    from s2aff.v2 import LOW

    c12 = [f"r{i}" for i in range(12)]
    c8 = c12[:8]
    # LOW + 0.03 is inside (LOW, HIGH) at a=1.0, but sharpens below LOW at a=1.4 -> no route!
    p_border = [LOW + 0.03, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    # p=0.40 stays uncertain at a=1.4 -> routes AND blends with RAW p_fast (0.92), NOT sharpened!
    p_mid = [0.40, 0.92, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    p_q1 = [0.48, 0.45, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.80, 0.01, 0.01]
    p_q2 = [0.46, 0.43, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.82, 0.01, 0.01]

    assert cascade.is_uncertain(cascade.Prediction(c8, p_border), 1.0) is True
    assert cascade.is_uncertain(cascade.Prediction(c8, p_border), 1.4) is False
    assert cascade.is_uncertain(cascade.Prediction(c8, p_mid), 1.4) is True

    class _Retr:
        def search(self, texts, k, *, rr):
            return [c12[:k] for _ in texts]

    class _PerRowScorer:
        def __init__(self, rows):
            self._rows = rows

        def score(self, texts, lists, cards=None):
            return [self._rows[t][: len(lst)] for t, lst in zip(texts, lists, strict=True)]

    pipe = cascade.Cascade(
        _Retr(),
        _PerRowScorer({"border": p_border, "mid": p_mid}),
        [_PerRowScorer({"border": p_q1, "mid": p_q1}), _PerRowScorer({"border": p_q2, "mid": p_q2})],
        preset="accurate",
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    out_border, out_mid = pipe.predict(["border", "mid"])
    ref_border = offline(
        "accurate",
        cascade.Prediction(c8, p_border),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    ref_mid = offline(
        "accurate",
        cascade.Prediction(c8, p_mid),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.4,
    )
    assert out_border == ref_border and out_border.routed is False
    assert out_mid == ref_mid and out_mid.routed is True
    # Blend uses raw p_mid (identical to a=1.0 blend on routed row)
    ref_mid_unsharpened = offline(
        "accurate",
        cascade.Prediction(c8, p_mid),
        [cascade.Prediction(c12, p_q1), cascade.Prediction(c12, p_q2)],
        routed_blend_weight=0.25,
        routing_sharpen=1.0,
    )
    assert out_mid == ref_mid_unsharpened


def test_per_preset_routing_sharpen_and_second_reader_band() -> None:
    c12 = [f"r{i}" for i in range(12)]
    c8 = c12[:8]
    # Both rows route from Stage-1 mmBERT (0.40 in (0.02, 0.98))
    p_fast = [0.40, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    # Row "conf": q1 is confident (0.99, rest 0.001) -> skips q2 under (0.05, 0.95)!
    # Row "unc":  q1 is uncertain (0.45) -> calls q2 and averages!
    q1_rows = {
        "conf": [0.99, 0.001] + [0.001] * 10,
        "unc": [0.45, 0.001] + [0.001] * 10,
    }
    q2_rows = {
        "conf": [0.01, 0.001] + [0.001] * 10,  # would change conf if erroneously called!
        "unc": [0.95, 0.001] + [0.001] * 10,
    }

    class _Retr:
        def search(self, texts, k, *, rr):
            return [c12[:k] for _ in texts]

    class _CountingScorer:
        def __init__(self, rows):
            self._rows = rows
            self.seen: list[str] = []

        def score(self, texts, lists, cards=None):
            self.seen.extend(texts)
            return [self._rows[t][: len(lst)] for t, lst in zip(texts, lists, strict=True)]

    q1 = _CountingScorer(q1_rows)
    q2 = _CountingScorer(q2_rows)
    pipe = cascade.Cascade(
        _Retr(),
        _CountingScorer({"conf": p_fast, "unc": p_fast}),
        [q1, q2],
        preset="accurate",
        second_reader_band=(0.05, 0.95),
    )
    out_conf, out_unc = pipe.predict(["conf", "unc"])
    assert q1.seen == ["conf", "unc"]
    assert q2.seen == ["unc"]  # confident first-reader row skipped second reader completely!
    assert out_conf.answer == ["r0"]
    assert out_unc.answer == ["r0"]
    assert out_unc.probabilities[0] == pytest.approx(0.70)

    # Exact parity with offline
    for text, live in (("conf", out_conf), ("unc", out_unc)):
        ref = offline(
            "accurate",
            cascade.Prediction(c8, p_fast),
            [cascade.Prediction(c12, q1_rows[text]), cascade.Prediction(c12, q2_rows[text])],
            second_reader_band=(0.05, 0.95),
        )
        assert live == ref

    # Invalid second_reader_band bounds rejected cleanly
    for bad_band in ([0.5, 0.5], [0.9, 0.1], [0.0, 0.95], [0.05, 1.0], [0.1]):
        with pytest.raises(ValueError, match="second_reader_band"):
            cascade.validate_second_reader_band(bad_band)
