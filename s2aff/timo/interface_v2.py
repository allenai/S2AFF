"""Opt-in multi-organization TIMO predictor for a local S2AFF v2 bundle."""

from __future__ import annotations

from s2aff import S2AFFV2
from s2aff.timo._pydantic import BaseModel, BaseSettings, Field, StrictStr
from s2aff.v2.cascade import Preset


class Instance(BaseModel):
    """One raw affiliation, using the legacy request field."""

    raw_affiliation: StrictStr = Field(description="Raw affiliation string")


class Prediction(BaseModel):
    """Retained organizations with one probability per ROR ID."""

    ror_ids: list[str] = Field(description="Matching ROR IDs in retrieval order, empty on abstention")
    probabilities: list[float] = Field(description="Calibrated probabilities aligned with ror_ids")
    preset: Preset
    ror_version: str
    routed: bool = Field(description="The fast reader deferred this row to Qwen")


class PredictorConfig(BaseSettings):
    """Startup configuration shared by all requests for this predictor."""

    preset: Preset = "balanced"
    cuda_graphs: bool = True
    fast_mode: bool = True
    device: str | None = None
    manifest_sha256: str | None = None
    ror_version: str | None = None
    shared_name_guard: bool | None = None

    class Config(BaseSettings.Config):
        env_prefix = "S2AFF_V2_"


class Predictor:
    """Load the extracted bundle once at TIMO startup."""

    def __init__(self, config: PredictorConfig, artifacts_dir: str) -> None:
        self.s2aff = S2AFFV2.from_pretrained(
            artifacts_dir,
            preset=config.preset,
            cuda_graphs=config.cuda_graphs,
            device=config.device,
            fast_mode=config.fast_mode,
            manifest_sha256=config.manifest_sha256,
            ror_version=config.ror_version,
            shared_name_guard=config.shared_name_guard,
        )

    def predict_batch(self, instances: list[Instance]) -> list[Prediction]:
        """Preserve the TIMO batch order, including duplicates and abstentions."""
        results = self.s2aff.predict([instance.raw_affiliation for instance in instances])
        return [Prediction(**vars(result)) for result in results]

    def close(self) -> None:
        """Release the per-predictor graph buffers after serving stops."""
        self.s2aff.close()
