"""Fixed-threshold routing between the fast reader and one or two Qwen seeds."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from . import HIGH, LOW, TAU

Preset = Literal["fast", "balanced", "accurate"]
QWEN_COUNTS = {"fast": 0, "balanced": 1, "accurate": 2}
PRESETS = tuple(QWEN_COUNTS)
FAST_K = 8
QWEN_K = 12
MAX_ROUTED_BLEND_WEIGHT = 0.5


def validate_routed_blend_weight(weight: object) -> float:
    """Require a finite routed mmBERT logit blend weight in ``[0.0, MAX_ROUTED_BLEND_WEIGHT]``."""
    if type(weight) not in (int, float) or not math.isfinite(weight) or not (0.0 <= weight <= MAX_ROUTED_BLEND_WEIGHT):
        raise ValueError(
            f"Invalid routed_blend_weight: {weight!r} (expected finite float in [0.0, {MAX_ROUTED_BLEND_WEIGHT}])"
        )
    return float(weight)


def validate_routing_sharpen(sharpen: object) -> float:
    """Require a finite routing-only mmBERT logit sharpening factor in ``[0.5, 2.5]``."""
    if type(sharpen) not in (int, float) or not math.isfinite(sharpen) or not (0.5 <= sharpen <= 2.5):
        raise ValueError(f"Invalid routing_sharpen: {sharpen!r} (expected finite float in [0.5, 2.5])")
    return float(sharpen)


def validate_second_reader_band(band: object) -> tuple[float, float] | None:
    """Validate optional ``(low, high)`` uncertainty band gating the second Qwen reader."""
    if band is None:
        return None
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


class Scores(Protocol):
    def score(self, texts: Sequence[str], lists: Sequence[list[str]]) -> list[list[float]]: ...


Cards = dict[tuple[str, str], str]


class Prepares(Protocol):
    """A reader that shares card bodies and packed inputs with compatible readers."""

    def score(
        self, texts: Sequence[str], lists: Sequence[list[str]], cards: Cards | None = None
    ) -> list[list[float]]: ...

    def prepare(self, texts: Sequence[str], lists: Sequence[list[str]], cards: Cards | None = None) -> Any: ...

    def run(self, prepared: Any) -> list[list[float]]: ...


class Concurrent(Protocol):
    """Score one prepared request with every seed, in seed order."""

    def __call__(self, prepared: Any) -> list[list[list[float]]]: ...


def _table(reader: object) -> object | None:
    """The card table of a reader that accepts shared card bodies, if any."""
    builder = getattr(reader, "builder", None)
    return getattr(builder, "table", None) if callable(getattr(reader, "prepare", None)) else None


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


def offline(
    preset: str,
    fast: Prediction | None,
    qwen: Sequence[Prediction],
    *,
    routed_blend_weight: float = 0.0,
    routing_sharpen: float = 1.0,
    second_reader_band: tuple[float, float] | None = None,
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
    if n == 2 and band2 is not None:
        lo, hi = band2
        if not any(lo < p < hi for p in qwen[0].probabilities):
            return blend_routed(Prediction(qwen[0].candidates, qwen[0].probabilities, routed=True), fast, w)
    return blend_routed(average(qwen[:n], routed=True), fast, w)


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
        second_reader_band: tuple[float, float] | None = None,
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
        # Card bodies depend only on the string, the record and the table. Readers that
        # share one table reuse the bodies built for mmBERT's first eight candidates.
        table = _table(fast)
        self._cards = table is not None and all(_table(reader) is table for reader in self.qwen)
        # Seeds with identical tokenization and batching share one packed upload.
        first = self.qwen[0] if self.qwen else None
        same = getattr(first, "same_inputs", None)
        self._shared = len(self.qwen) > 1 and callable(same) and all(same(reader) for reader in self.qwen[1:])
        # CUDA seeds that share the upload also run concurrently, one stream each.
        pair = getattr(first, "concurrent", None) if self._shared else None
        self._concurrent: Concurrent | None = pair(self.qwen[1:]) if callable(pair) else None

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
        cards: Cards | None = {} if self._cards and self.qwen else None
        values = (
            self.fast.score(texts, lists) if cards is None else cast(Prepares, self.fast).score(texts, lists, cards)
        )
        output = [Prediction(c, p) for c, p in zip(lists, values, strict=True)]
        selected = [i for i, item in enumerate(output) if self.qwen and is_uncertain(item, self.routing_sharpen)]
        if scored is not None:
            for i in selected:
                if not scored[i]:
                    output[i] = Prediction(output[i].candidates, output[i].probabilities, routed=True)
            selected = [i for i in selected if scored[i]]
        if selected:
            queries = [texts[i] for i in selected]
            lists = [ranked[i] for i in selected]
            readers = [cast(Prepares, reader) for reader in self.qwen]
            if len(self.qwen) == 2 and self.second_reader_band is not None:
                lo, hi = self.second_reader_band
                scores0 = (
                    readers[0].score(queries, lists, cards) if cards is not None else self.qwen[0].score(queries, lists)
                )
                need2 = [k for k, p0 in enumerate(scores0) if any(lo < p < hi for p in p0)]
                scores1_map: dict[int, list[float]] = {}
                if need2:
                    q2_queries = [queries[k] for k in need2]
                    q2_lists = [lists[k] for k in need2]
                    s2 = (
                        readers[1].score(q2_queries, q2_lists, cards)
                        if cards is not None
                        else self.qwen[1].score(q2_queries, q2_lists)
                    )
                    scores1_map = dict(zip(need2, s2, strict=True))
                for k, (idx, p0) in enumerate(zip(selected, scores0, strict=True)):
                    if k in scores1_map:
                        combined = average(
                            [Prediction(ranked[idx], p0), Prediction(ranked[idx], scores1_map[k])], routed=True
                        )
                    else:
                        combined = Prediction(ranked[idx], p0, routed=True)
                    output[idx] = blend_routed(combined, output[idx], self.routed_blend_weight)
            else:
                if self._shared:
                    prepared = readers[0].prepare(queries, lists, cards)
                    if self._concurrent is not None:
                        scores = self._concurrent(prepared)
                    else:
                        scores = [reader.run(prepared) for reader in readers]
                elif cards is not None:
                    scores = [reader.score(queries, lists, cards) for reader in readers]
                else:
                    scores = [reader.score(queries, lists) for reader in self.qwen]
                for idx, vectors in zip(selected, zip(*scores, strict=True), strict=True):
                    members = [Prediction(ranked[idx], p) for p in vectors]
                    output[idx] = blend_routed(average(members, routed=True), output[idx], self.routed_blend_weight)
        return output
