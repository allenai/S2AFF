"""Fixed-threshold routing between the fast reader and the Qwen readers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from . import HIGH, LOW, TAU

Preset = Literal["fast", "balanced", "accurate"]
QWEN_COUNTS = {"fast": 0, "balanced": 1, "accurate": 2}
PRESETS = tuple(QWEN_COUNTS)
FAST_K = 8
QWEN_K = 12
MAX_ROUTED_BLEND_WEIGHT = 0.5


def validate_routed_blend_weight(weight: object) -> float:
    """Require a finite routed mmBERT logit blend weight in ``[0.0, MAX_ROUTED_BLEND_WEIGHT]``."""
    if (
        (type(weight) is not int and type(weight) is not float)
        or not math.isfinite(weight)
        or not (0.0 <= weight <= MAX_ROUTED_BLEND_WEIGHT)
    ):
        raise ValueError(
            f"Invalid routed_blend_weight: {weight!r} (expected finite float in [0.0, {MAX_ROUTED_BLEND_WEIGHT}])"
        )
    return float(weight)


def validate_routing_sharpen(sharpen: object) -> float:
    """Require a finite routing-only mmBERT logit sharpening factor in ``[0.5, 2.5]``."""
    if (
        (type(sharpen) is not int and type(sharpen) is not float)
        or not math.isfinite(sharpen)
        or not (0.5 <= sharpen <= 2.5)
    ):
        raise ValueError(f"Invalid routing_sharpen: {sharpen!r} (expected finite float in [0.5, 2.5])")
    return float(sharpen)


def validate_second_reader_band(band: object) -> tuple[float, float]:
    """Validate the ``(low, high)`` uncertainty band gating the second Qwen reader."""
    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ValueError(f"Invalid second_reader_band: {band!r}")
    lo, hi = band
    if (
        type(lo) not in (int, float)
        or type(hi) not in (int, float)
        or not (math.isfinite(lo) and math.isfinite(hi))
        or not (0.0 < lo < hi < 1.0)
    ):
        raise ValueError(f"Invalid second_reader_band bounds: {band!r}")
    return (float(lo), float(hi))


class Search(Protocol):
    def search(self, texts: Sequence[str], k: int, *, rr: bool) -> list[list[str]]: ...

    def standalone(self, text: str) -> list[str] | None: ...


Cards = dict[tuple[str, str], str]


class Scores(Protocol):
    def score(
        self, texts: Sequence[str], lists: Sequence[list[str]], cards: Cards | None = None
    ) -> list[list[float]]: ...


@dataclass(frozen=True)
class Prediction:
    """A ranked, aligned probability vector from the final stage for this row."""

    candidates: list[str]
    probabilities: list[float]
    routed: bool = False

    def __post_init__(self) -> None:
        if (
            not self.candidates
            or len(self.candidates) != len(self.probabilities)
            or any(not isinstance(c, str) or not c for c in self.candidates)
            or len(set(self.candidates)) != len(self.candidates)
            or not all(type(p) in (float, int) and 0 <= p <= 1 for p in self.probabilities)
        ):
            raise ValueError("Invalid candidate or probability vector")

    @property
    def answer(self) -> list[str]:
        """Keep all records meeting the fixed threshold in retrieval order."""
        return [c for c, p in zip(self.candidates, self.probabilities, strict=True) if p >= TAU]

    @property
    def uncertain(self) -> bool:
        return any(LOW < p < HIGH for p in self.probabilities)


def average(members: Sequence[Prediction], *, routed: bool = False) -> Prediction:
    """Average aligned candidate probabilities without thresholding individual seeds."""
    if not members or any(m.candidates != members[0].candidates for m in members):
        raise ValueError("Ensemble requires aligned candidate IDs")
    values = [math.fsum(ps) / len(ps) for ps in zip(*(m.probabilities for m in members), strict=True)]
    return Prediction(members[0].candidates, values, routed)


def _logit(p: float) -> float:
    pc = min(max(p, 1e-5), 1.0 - 1e-5)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))


def blend_routed(qwen: Prediction, fast: Prediction, weight: float) -> Prediction:
    """Combine routed Qwen probabilities with Stage-1 mmBERT logits on the top-``FAST_K`` prefix."""
    w = validate_routed_blend_weight(weight)
    if w == 0.0:
        return qwen
    if qwen.candidates[: len(fast.candidates)] != fast.candidates:
        raise ValueError("Routed blend requires matching fast candidate prefix")
    probs = [
        _sigmoid((1.0 - w) * _logit(pq) + w * _logit(fast.probabilities[j])) if j < len(fast.probabilities) else pq
        for j, pq in enumerate(qwen.probabilities)
    ]
    return Prediction(qwen.candidates, probs, routed=qwen.routed)


def is_uncertain(pred: Prediction, routing_sharpen: float = 1.0) -> bool:
    """Check whether any candidate falls inside the Stage-1 routing band ``(LOW, HIGH)``."""
    if routing_sharpen == 1.0:
        return pred.uncertain
    return any(LOW < _sigmoid(routing_sharpen * _logit(p)) < HIGH for p in pred.probabilities)


def needs_second(pred: Prediction, band: tuple[float, float]) -> bool:
    """Apply Accurate's open uncertainty interval to the first Qwen reader."""
    lo, hi = band
    return any(lo < p < hi for p in pred.probabilities)


class Cascade:
    """Run exactly the readers needed by the selected preset on each batch."""

    def __init__(
        self,
        retriever: Search,
        fast: Scores | None,
        qwen: Sequence[Scores] = (),
        *,
        preset: str = "balanced",
        rr: bool = True,
        routed_blend_weight: float = 0.0,
        routing_sharpen: float = 1.0,
        second_reader_band: tuple[float, float] = (0.1, 0.9),
    ) -> None:
        if preset not in PRESETS:
            raise ValueError("Unknown preset")
        if fast is None:
            raise ValueError("Missing mmBERT reader")
        self.routed_blend_weight = validate_routed_blend_weight(routed_blend_weight)
        self.routing_sharpen = validate_routing_sharpen(routing_sharpen)
        self.second_reader_band = validate_second_reader_band(second_reader_band)
        n = QWEN_COUNTS[preset]
        if len(qwen) < n or (n == 2 and qwen[0] is qwen[1]):
            raise ValueError(f"{preset} requires {n} distinct Qwen readers")
        self.retriever = retriever
        self.fast = fast
        self.qwen = qwen[:n]
        self.preset = preset
        self.rr = rr

    def predict(self, texts: Sequence[str], *, scored: Sequence[bool] | None = None) -> list[Prediction]:
        """Retrieve once and score the selected prefix, preserving duplicate queries and order.

        Args:
            texts: Affiliation strings.
            scored: Optional per-row flags. A row marked False needs only its routing
                decision. If it routes, it keeps the mmBERT vector with ``routed=True``
                and no Qwen reader scores it. Callers must discard its probabilities.
        """
        if isinstance(texts, str) or any(not isinstance(t, str) for t in texts):
            raise TypeError("Expected a sequence of affiliation strings")
        if scored is not None and len(scored) != len(texts):
            raise ValueError("Expected one scored flag per string")
        if not texts:
            return []
        k = FAST_K if self.preset == "fast" else QWEN_K
        ranked = self.retriever.search(texts, k, rr=self.rr)
        if len(ranked) != len(texts) or any(len(x) != k or len(set(x)) != k for x in ranked):
            raise ValueError("Invalid retrieval coverage")
        lists = [x[:FAST_K] for x in ranked]
        # All readers use one table. Reuse the text of each card while packing each reader separately.
        cards: Cards = {}
        values = self.fast.score(texts, lists, cards)
        output = [Prediction(c, p) for c, p in zip(lists, values, strict=True)]
        selected = [i for i, item in enumerate(output) if self.qwen and is_uncertain(item, self.routing_sharpen)]
        if scored is not None:
            for i in selected:
                if not scored[i]:
                    output[i] = Prediction(output[i].candidates, output[i].probabilities, routed=True)
            selected = [i for i in selected if scored[i]]
        if not selected:
            return output

        def score(reader: Scores, indices: list[int]) -> dict[int, Prediction]:
            lists = [ranked[i] for i in indices]
            vectors = reader.score([texts[i] for i in indices], lists, cards)
            return {i: Prediction(ranked[i], p, routed=True) for i, p in zip(indices, vectors, strict=True)}

        first = score(self.qwen[0], selected)
        if self.preset == "accurate":
            uncertain = [i for i, item in first.items() if needs_second(item, self.second_reader_band)]
            if uncertain:
                for i, second in score(self.qwen[1], uncertain).items():
                    first[i] = average((first[i], second), routed=True)
        for i, item in first.items():
            output[i] = blend_routed(item, output[i], self.routed_blend_weight)
        return output
