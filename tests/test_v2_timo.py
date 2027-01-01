"""The opt-in TIMO v2 contract is a lossless batch adapter over S2AFFV2."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest
from s2aff.timo.interface_v2 import Instance, Prediction, Predictor, PredictorConfig
from s2aff.v2.api import AffiliationResult
from s2aff.v2.cascade import PRESETS
from s2aff.v2.io import digest
from v2_fixtures import TEXTS, VERSION


@pytest.mark.parametrize("preset", PRESETS)
def test_timo_batch_matches_single_and_public_api(bundle, preset):
    config = PredictorConfig(preset=preset, device="cpu", cuda_graphs=True)
    predictor = Predictor(config, str(bundle))
    try:
        instances = [Instance(raw_affiliation=t) for t in TEXTS + [TEXTS[0]]]
        assert predictor.predict_batch([]) == []
        batch = predictor.predict_batch(instances)
        assert batch == [predictor.predict_batch([item])[0] for item in instances]
        assert batch[0] == batch[-1]
        for instance, prediction in zip(instances, batch, strict=True):
            assert isinstance(prediction, Prediction)
            assert json.loads(prediction.json()) == vars(predictor.s2aff.predict(instance.raw_affiliation))
            assert prediction.preset == preset and prediction.ror_version == VERSION
            if not instance.raw_affiliation:
                assert prediction.ror_ids == prediction.probabilities == [] and not prediction.routed
                continue
            assert prediction.routed == (preset in ("balanced", "accurate"))
            assert len(prediction.ror_ids) == len(prediction.probabilities) > 1
    finally:
        predictor.close()
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict_batch(instances)


def test_startup_settings_validation_and_abstention(bundle, monkeypatch):
    monkeypatch.setenv("S2AFF_V2_PRESET", "fast")
    monkeypatch.setenv("S2AFF_V2_CUDA_GRAPHS", "true")
    monkeypatch.setenv("S2AFF_V2_DEVICE", "cpu")
    monkeypatch.setenv("S2AFF_V2_ROR_VERSION", VERSION)
    monkeypatch.setenv("S2AFF_V2_MANIFEST_SHA256", digest(bundle / "manifest.json"))
    config = PredictorConfig()
    assert config.preset == "fast" and config.cuda_graphs and config.device == "cpu"
    predictor = Predictor(config, str(bundle))
    calls = []

    def abstain(texts):
        calls.append(texts)
        return [AffiliationResult([], [], "fast", VERSION, False) for _ in texts]

    try:
        monkeypatch.setattr(predictor.s2aff, "predict", abstain)
        result = predictor.predict_batch([Instance(raw_affiliation="x"), Instance(raw_affiliation="y")])
        assert calls == [["x", "y"]]
        assert [p.dict() for p in result] == [
            {"ror_ids": [], "probabilities": [], "ror_version": VERSION, "preset": "fast", "routed": False}
        ] * 2
    finally:
        predictor.close()
    with pytest.raises(ValueError, match="Manifest SHA-256"):
        Predictor(PredictorConfig(manifest_sha256="0" * 64), str(bundle))
    with pytest.raises(ValueError, match="ror_version"):
        Predictor(PredictorConfig(ror_version="wrong"), str(bundle))
    with pytest.raises(ValueError):
        PredictorConfig(preset=cast(Any, "unknown"))
    with pytest.raises(ValueError):
        Instance(raw_affiliation=cast(Any, 123))
