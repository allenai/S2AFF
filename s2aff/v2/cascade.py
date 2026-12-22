"""Fixed-threshold routing between the fast reader and one or two Qwen seeds."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from . import HIGH, LOW, TAU

Preset = Literal["fast", "balanced", "accurate", "single_qwen"]
QWEN_COUNTS = {"fast": 0, "balanced": 1, "accurate": 2, "single_qwen": 1}
PRESETS = tuple(QWEN_COUNTS)
FAST_K = 8
QWEN_K = 12


class Search(Protocol):
    def search(self, texts: Sequence[str], k: int, *, rr: bool) -> list[list[str]]: ...


class Scores(Protocol):
    def score(self, texts: Sequence[str], lists: Sequence[list[str]]) -> list[list[float]]: ...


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


def offline(preset: str, fast: Prediction | None, qwen: Sequence[Prediction]) -> Prediction:
    """Replay a cascade from already-scored vectors for one affiliation."""
    if preset not in PRESETS:
        raise ValueError("Unknown preset")
    if qwen and (
        any(m.candidates != qwen[0].candidates for m in qwen)
        or (fast and qwen[0].candidates[:FAST_K] != fast.candidates)
    ):
        raise ValueError("Reference readers used different retrieval lists")
    if preset != "single_qwen":
        if fast is None or len(fast.candidates) != FAST_K:
            raise ValueError("Expected mmBERT at K=8")
        if preset == "fast" or not fast.uncertain:
            return fast
    n = 2 if preset == "accurate" else 1
    if len(qwen) < n or len(qwen[0].candidates) != QWEN_K:
        raise ValueError("Missing Qwen predictions at K=12")
    return average(qwen[:n], routed=preset != "single_qwen")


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
    ) -> None:
        if preset not in PRESETS:
            raise ValueError("Unknown preset")
        if preset != "single_qwen" and fast is None:
            raise ValueError("Missing mmBERT reader")
        n = QWEN_COUNTS[preset]
        if len(qwen) < n or (n == 2 and qwen[0] is qwen[1]):
            raise ValueError(f"{preset} requires {n} distinct Qwen readers")
        self.retriever = retriever
        self.fast = fast if preset != "single_qwen" else None
        self.qwen = qwen[:n]
        self.preset = preset
        self.rr = rr

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Retrieve once and score the selected prefix, preserving duplicate queries and order."""
        if isinstance(texts, str) or any(not isinstance(t, str) for t in texts):
            raise TypeError("Expected a sequence of affiliation strings")
        if not texts:
            return []
        k = FAST_K if self.preset == "fast" else QWEN_K
        ranked = self.retriever.search(texts, k, rr=self.rr)
        if len(ranked) != len(texts) or any(len(x) != k or len(set(x)) != k for x in ranked):
            raise ValueError("Invalid retrieval coverage")
        if self.fast is None:
            selected = list(range(len(texts)))
            output = []
        else:
            lists = [x[:FAST_K] for x in ranked]
            values = self.fast.score(texts, lists)
            output = [Prediction(c, p) for c, p in zip(lists, values, strict=True)]
            selected = [i for i, item in enumerate(output) if self.qwen and item.uncertain]
        if selected:
            queries = [texts[i] for i in selected]
            lists = [ranked[i] for i in selected]
            scores = [reader.score(queries, lists) for reader in self.qwen]
            for idx, vectors in zip(selected, zip(*scores, strict=True), strict=True):
                members = [Prediction(ranked[idx], p) for p in vectors]
                if self.fast is None:
                    output.append(members[0])
                else:
                    output[idx] = average(members, routed=True)
        return output
