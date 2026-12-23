"""Local, multi-organization inference for the four v2 serving presets."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self, overload

from . import TAU, _bundle, shared_names
from .cascade import QWEN_COUNTS, Cascade, Prediction, Preset


@dataclass(frozen=True)
class AffiliationResult:
    """One affiliation's retained ROR IDs and aligned probabilities, in retrieval order."""

    ror_ids: list[str]
    probabilities: list[float]
    preset: Preset
    ror_version: str
    routed: bool


def _calibrate(p: float, temperature: float) -> float:
    """Temperature-scale a retained probability without changing the decision at 0.5."""
    if temperature == 1 or p == TAU or p == 1:
        return p
    return 1 / (1 + math.exp((math.log1p(-p) - math.log(p)) / temperature))


class S2AFFV2:
    """Load a verified local bundle once, then predict strings or ordered batches."""

    def __init__(
        self, pipeline: Cascade, bundle: _bundle.Bundle, preset: Preset, batch_size: int, resources: ExitStack
    ) -> None:
        self._pipeline: Cascade | None = pipeline
        self._bundle = bundle
        self._preset = preset
        self._batch_size = batch_size
        self._resources = resources

    @classmethod
    def from_pretrained(
        cls,
        bundle_dir: str | Path,
        preset: Preset = "balanced",
        cuda_graphs: bool = False,
        device: str | None = None,
        *,
        manifest_sha256: str | None = None,
        ror_version: str | None = None,
        shared_name_guard: bool | None = None,
    ) -> S2AFFV2:
        """Verify checksums and metadata, then load only the selected serving stages.

        Args:
            bundle_dir: Local, immutable bundle described in docs/V2_SERVING.md.
            preset: One of balanced, fast, accurate or single_qwen.
            cuda_graphs: Keep CUDA graphs for eligible shapes until close().
            device: CPU or CUDA device string. Defaults to CUDA if available.
            manifest_sha256: Optional trusted SHA-256 of the root manifest itself.
            ror_version: Optional required release in addition to internal consistency.
            shared_name_guard: Default on for bundles with the shared-name index.
                False disables abstention. True requires the index even for legacy bundles.
        """
        root = Path(bundle_dir).resolve(strict=True)
        bundle = _bundle.verify(
            root, preset, manifest_sha256=manifest_sha256, ror_version=ror_version, shared_name_guard=shared_name_guard
        )

        import torch

        from . import qcards, serving
        from .predict import load_scorer
        from .reader import MMBERT, QWEN
        from .retriever import Index

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kind = torch.device(device).type
        if kind not in ("cuda", "cpu"):
            raise ValueError("Expected a CPU or CUDA device")
        release = root / "registry"
        index = Index.load(root / _bundle.RETRIEVER_BASE, root / "retriever.pt", release, device)
        table = qcards.Table(release / "ror_rich.jsonl")
        if len(index.ids) != bundle.indexed or index.known != table.meta.keys():
            raise ValueError("Registry coverage differs from index or release manifest")
        mm = None
        if preset != "single_qwen":
            mm = load_scorer(MMBERT, root / _bundle.MM_BASE, table, root / "mmbert.pt", device, live=True)
        qwen = [
            load_scorer(QWEN, root / _bundle.QWEN_BASE, table, root / name, device, live=True)
            for name in _bundle.QWEN_WEIGHTS[: QWEN_COUNTS[preset]]
        ]
        pipeline = Cascade(index, mm, qwen, preset=preset, rr=True)
        with ExitStack() as stack:
            if cuda_graphs:
                readers = [mm, *qwen] if mm is not None else qwen
                stack.enter_context(serving.cuda_graphs(index, *readers))
            # CPU kernels use dynamic padding. Fix their input to one query to keep
            # both retrieval and reader scores invariant to neighboring strings.
            return cls(pipeline, bundle, preset, 512 if kind == "cuda" else 1, stack.pop_all())

    @property
    def preset(self) -> Preset:
        return self._preset

    @property
    def ror_version(self) -> str:
        return self._bundle.ror_version

    def _result(self, text: str, prediction: Prediction) -> AffiliationResult:
        names = self._bundle.shared_names
        if names is not None and shared_names.abstains(text, names):
            return AffiliationResult([], [], self.preset, self.ror_version, prediction.routed)
        stage = "mmbert"
        if prediction.routed or self.preset == "single_qwen":
            stage = "qwen_pair" if self.preset == "accurate" else "qwen"
        temperature = self._bundle.temperatures[stage]
        scores = [_calibrate(p, temperature) for p in prediction.probabilities if p >= TAU]
        return AffiliationResult(prediction.answer, scores, self.preset, self.ror_version, prediction.routed)

    @overload
    def predict(self, affiliations: str) -> AffiliationResult: ...

    @overload
    def predict(self, affiliations: list[str]) -> list[AffiliationResult]: ...

    def predict(self, affiliations: str | list[str]) -> AffiliationResult | list[AffiliationResult]:
        """Return one result per input, preserving duplicates, order and empty matches."""
        if self._pipeline is None:
            raise RuntimeError("S2AFFV2 is closed")
        texts = [affiliations] if isinstance(affiliations, str) else affiliations
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise TypeError("Expected a string or a list of affiliation strings")
        results = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            predictions = self._pipeline.predict(batch)
            results.extend(self._result(text, item) for text, item in zip(batch, predictions, strict=True))
        return results[0] if isinstance(affiliations, str) else results

    def close(self) -> None:
        """Release graphs and model references after draining outstanding requests."""
        self._resources.close()
        self._pipeline = None

    def __enter__(self) -> Self:
        if self._pipeline is None:
            raise RuntimeError("S2AFFV2 is closed")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()
