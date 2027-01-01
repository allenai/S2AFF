"""Local, multi-organization inference for the three v2 serving presets."""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from types import TracebackType
from typing import Self, overload

from . import TAU, _bundle, shared_names
from .cascade import QWEN_COUNTS, Cascade, Prediction, Preset

# Bound preprocessing too, before segmentation, normalization and tokenization.
MAX_AFFILIATION_CHARS = 16_384


@contextmanager
def _serving_precision() -> Generator[None, None, None]:
    """Isolate loading and inference from caller autocast. SPECTER3 sets its own precision."""
    import torch

    with ExitStack() as stack:
        for kind in ("cpu", "cuda"):
            if torch.is_autocast_enabled(kind):
                stack.enter_context(torch.autocast(kind, enabled=False))
        yield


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
    """Load a verified local bundle once, then predict strings or ordered batches.

    One instance is safe to share between threads. Calls to ``predict`` and ``close``
    run one at a time, so a cold CUDA graph capture never overlaps another request.
    """

    def __init__(
        self,
        pipeline: Cascade,
        bundle: _bundle.Bundle,
        preset: Preset,
        batch_size: int,
        resources: ExitStack,
    ) -> None:
        self._pipeline: Cascade | None = pipeline
        self._bundle = bundle
        self._preset = preset
        self._batch_size = batch_size
        self._resources = resources
        self._lock = RLock()

    @classmethod
    @_serving_precision()
    def from_pretrained(
        cls,
        bundle_dir: str | Path,
        preset: Preset = "balanced",
        cuda_graphs: bool = True,
        device: str | None = None,
        *,
        manifest_sha256: str | None = None,
        ror_version: str | None = None,
        shared_name_guard: bool | None = None,
    ) -> S2AFFV2:
        """Verify checksums and metadata, then load only the selected serving stages.

        Args:
            bundle_dir: Local, immutable bundle described in docs/V2_SERVING.md.
            preset: One of fast, balanced or accurate.
            cuda_graphs: Enable fixed-shape CUDA replay on supported devices. Disable for eager execution.
            device: CPU or CUDA device string. Defaults to CUDA if available.
            manifest_sha256: Optional trusted SHA-256 of the root manifest itself.
            ror_version: Optional required release in addition to internal consistency.
            shared_name_guard: Disable abstention with False. The index is always verified.
        """
        root = Path(bundle_dir).resolve(strict=True)
        bundle = _bundle.verify(
            root, preset, manifest_sha256=manifest_sha256, ror_version=ror_version, shared_name_guard=shared_name_guard
        )

        import torch

        from . import _packed, qcards, serving
        from .reader import Reader, Scorer, load_scorer
        from .retriever import Index

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        kind = torch.device(device).type
        if kind not in ("cuda", "cpu"):
            raise ValueError("Expected a CPU or CUDA device")
        release = root / "registry"
        index = Index.from_bundle(bundle, device)
        table = qcards.Table(release / "ror_rich.jsonl")
        if len(index.ids) != bundle.indexed or index.known != table.meta.keys():
            raise ValueError("Registry coverage differs from index or release manifest")
        mm = load_scorer(root / _bundle.MM_BASE, table, root / "mmbert.pt", device)
        n_qwen = QWEN_COUNTS[preset]
        qwen = []
        if n_qwen:
            cuda = kind == "cuda"
            pairs = Reader.load_shared(
                root / _bundle.QWEN_BASE,
                root / _bundle.SHARED_QWEN_BASE_WEIGHTS,
                table,
                [root / name for name in _bundle.QWEN_WEIGHTS[:n_qwen]],
                device,
                fp16=cuda,
            )
            budget, size = (1024, 8) if cuda else (16384, 64)
            qwen = [Scorer(r, b, device, fp16=cuda, budget=budget, size=size) for r, b in pairs]
        pipeline = Cascade(
            index,
            mm,
            qwen,
            preset=preset,
            rr=True,
            routed_blend_weight=bundle.routed_blend_weight,
            routing_sharpen=bundle.routing_sharpen,
            second_reader_band=bundle.second_reader_band,
        )
        if kind == "cuda":
            _packed.enable(index, mm, qwen)
        with ExitStack() as stack:
            if cuda_graphs:
                stack.enter_context(serving.cuda_graphs(index, mm, *qwen))
            # CPU kernels use dynamic padding. Fix their input to one query to keep
            # both retrieval and reader scores invariant to neighboring strings.
            batch = 512 if kind == "cuda" else 1
            return cls(pipeline, bundle, preset, batch, stack.pop_all())

    @property
    def preset(self) -> Preset:
        return self._preset

    @property
    def ror_version(self) -> str:
        return self._bundle.ror_version

    def _abstains(self, text: str) -> bool:
        names = self._bundle.shared_names
        return names is not None and shared_names.abstains(text, names)

    def _result(self, prediction: Prediction, abstain: bool) -> AffiliationResult:
        if abstain:
            return AffiliationResult([], [], self.preset, self.ror_version, prediction.routed)
        stage = "mmbert"
        if prediction.routed:
            stage = "qwen_pair" if self.preset == "accurate" else "qwen"
        temperature = self._bundle.temperatures[stage]
        scores = [_calibrate(p, temperature) for p in prediction.probabilities if p >= TAU]
        return AffiliationResult(prediction.answer, scores, self.preset, self.ror_version, prediction.routed)

    @overload
    def predict(self, affiliations: str) -> AffiliationResult: ...

    @overload
    def predict(self, affiliations: list[str]) -> list[AffiliationResult]: ...

    def predict(self, affiliations: str | list[str]) -> AffiliationResult | list[AffiliationResult]:
        """Return one result per input, preserving duplicates, order and empty matches.

        Each distinct string runs once. Fixed shapes keep every result independent of
        neighboring inputs, so repeated strings receive copies of the same result.
        Concurrent calls from several threads are serialized.
        """
        with self._lock, _serving_precision():
            pipeline = self._pipeline
            if pipeline is None:
                raise RuntimeError("S2AFFV2 is closed")
            texts = [affiliations] if isinstance(affiliations, str) else affiliations
            if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
                raise TypeError("Expected a string or a list of affiliation strings")
            return self._predict(pipeline, affiliations, texts)

    def _predict(
        self, pipeline: Cascade, affiliations: str | list[str], texts: list[str]
    ) -> AffiliationResult | list[AffiliationResult]:
        done: dict[str, AffiliationResult] = {}
        abstain = {}
        for text in dict.fromkeys(texts):
            if len(text) > MAX_AFFILIATION_CHARS or not text.strip():
                done[text] = AffiliationResult([], [], self.preset, self.ror_version, False)
                continue
            ids = pipeline.retriever.standalone(text)
            if ids is not None:
                done[text] = AffiliationResult(ids, [1.0] * len(ids), self.preset, self.ror_version, False)
                continue
            abstain[text] = self._abstains(text)
        # Fast never routes, so an abstention needs no model output at all. Other
        # presets still run mmBERT to report routing, but skip Qwen for these rows.
        pending = list(abstain)
        if self.preset == "fast":
            done.update(
                (text, AffiliationResult([], [], self.preset, self.ror_version, False))
                for text in pending
                if abstain[text]
            )
            pending = [text for text in pending if not abstain[text]]
        for start in range(0, len(pending), self._batch_size):
            batch = pending[start : start + self._batch_size]
            skip = [abstain[text] for text in batch]
            if any(skip):
                predictions = pipeline.predict(batch, scored=[not x for x in skip])
            else:
                predictions = pipeline.predict(batch)
            for text, item in zip(batch, predictions, strict=True):
                done[text] = self._result(item, abstain[text])
        results = [
            replace(done[t], ror_ids=list(done[t].ror_ids), probabilities=list(done[t].probabilities)) for t in texts
        ]
        return results[0] if isinstance(affiliations, str) else results

    def close(self) -> None:
        """Release graphs and model references after the running request, if any. Idempotent."""
        with self._lock:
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
