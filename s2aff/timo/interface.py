"""
This file contains the classes required by Semantic Scholar's
TIMO tooling.

You must provide a wrapper around your model, as well
as a definition of the objects it expects, and those it returns.
"""

import logging
from os.path import basename, exists, join
from typing import Optional

import torch

from s2aff import S2AFF
from s2aff.consts import PATHS
from s2aff.model import NERPredictor, PairwiseRORLightGBMReranker
from s2aff.ror import RORIndex
from s2aff.timo._pydantic import BaseModel, BaseSettings, Field

logger = logging.getLogger("s2aff")


class Instance(BaseModel):
    """
    Describes one Instance over which the model performs inference.

    The fields below are examples only; please replace them with
    appropriate fields for your model.

    To learn more about declaring pydantic model fields, please see:
    https://pydantic-docs.helpmanual.io/
    """

    raw_affiliation: str = Field(description="Raw affiliation string")



class Prediction(BaseModel):
    """
    Describes the outcome of inference for one Instance

    The fields below are examples only; please replace them with
    appropriate fields for your model.

    To learn more about declaring pydantic model fields, please see:
    https://pydantic-docs.helpmanual.io/
    """

    ror_id: str = Field(description="ROR id for the top result")
    display_name: str = Field(description="Standardized name for the top result")
    score: float = Field(description="Score from the LightGBM stage model for the top result")
    main: list[str] = Field(description="Main affiliation strings from NER step")
    child: list[str] = Field(description="Child affiliation strings from NER step")
    address: list[str] = Field(description="Address affiliation strings from NER step")
    ror_version: Optional[str] = Field(  # noqa: UP045 - Pydantic evaluates this annotation on Python 3.9
        default=None, description="ROR data version the answer was computed with, also set for no-matches"
    )

class PredictorConfig(BaseSettings):
    """
    Configuration required by the model to do its work.
    Uninitialized fields will be set via Environment variables.

    The fields below are examples only; please replace them with ones
    appropriate for your model. These serve as a record of the ENV
    vars the consuming application needs to set.
    """


class Predictor:
    """
    Interface on to your underlying model.

    This class is instantiated at application startup as a singleton.
    You should initialize your model inside of it, and implement
    prediction methods.

    If you specified an artifacts.tar.gz for your model, it will
    have been extracted to `artifacts_dir`, provided as a constructor
    arg below.
    """

    _config: PredictorConfig
    _artifacts_dir: str

    def __init__(self, config: PredictorConfig, artifacts_dir: str):
        self._config = config
        self._artifacts_dir = artifacts_dir
        self._load_model()

    def _get_artifact_path(self, path_key: str) -> str:
        """Get artifact path, falling back to public S3 URL if not in artifacts dir."""
        local_path = join(self._artifacts_dir, basename(PATHS[path_key]))
        if exists(local_path):
            return local_path
        return PATHS[path_key]

    def _load_model(self) -> None:
        """
        Perform whatever start-up operations are required to get your
        model ready for inference. This operation is performed only once
        during the application life-cycle.
        """
        # NERModel raises if use_cuda=True and cuda is unavailable, so this has to
        # degrade rather than pass the request through. NER still works on CPU, just
        # far slower, and nothing else surfaces the demotion.
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            logger.info("CUDA available - running NER on %s", torch.cuda.get_device_name(0))
        else:
            # is_available() reports False without saying why; init() raises the
            # underlying CUDA error, which names a driver/runtime mismatch outright.
            try:
                torch.cuda.init()
                reason = "no reason reported"
            except Exception as e:  # noqa: BLE001 - diagnostics must never prevent the CPU fallback
                reason = str(e)
            logger.warning(
                "CUDA unavailable - running NER on CPU (torch %s, built against CUDA %s): %s",
                torch.__version__,
                torch.version.cuda,
                reason,
            )
        # simpletransformers logs " Converting to features started." at INFO on every
        # predict() call. Set here, not on import, so library users and fit() keep it.
        logging.getLogger("simpletransformers").setLevel(logging.WARNING)
        ner_predictor = NERPredictor(model_path=self._get_artifact_path("ner_model"), use_cuda=use_cuda)
        ror_index = RORIndex(
            ror_data_path=self._get_artifact_path("ror_data"),
            country_info_path=self._get_artifact_path("country_info"),
            works_counts_path=self._get_artifact_path("openalex_works_counts"),
        )
        pairwise_model = PairwiseRORLightGBMReranker(
            ror_index,
            model_path=self._get_artifact_path("lightgbm_model"),
            kenlm_model_path=self._get_artifact_path("kenlm_model"),
        )
        self.s2aff = S2AFF(ner_predictor, ror_index, pairwise_model)

    @staticmethod
    def convert_raw_prediction_to_Prediction(prediction) -> Prediction:
        if len(prediction["stage2_candidates"]) == 0:
            prediction_instance = Prediction(
                ror_id="",
                display_name="",
                score=0,
                main=[],
                child=[],
                address=[],
                ror_version=prediction.get("ror_version"),
            )
        else:
            prediction_instance = Prediction(
                ror_id=prediction["stage2_candidates"][0],
                display_name=prediction["top_candidate_display_name"],
                score=prediction["stage2_scores"][0],
                main=prediction["main_from_ner"],
                child=prediction["child_from_ner"],
                address=prediction["address_from_ner"],
                ror_version=prediction.get("ror_version"),
            )

        return prediction_instance

    def predict_batch(self, instances: list[Instance]) -> list[Prediction]:
        """
        Method called by the client application. One or more Instances will
        be provided, and the caller expects a corresponding Prediction for
        each one.

        If your model gets performance benefits from batching during inference,
        implement that here, explicitly.

        Otherwise, you can leave this method as-is and just implement
        `predict_one()` above. The default implementation here passes
        each Instance into `predict_one()`, one at a time.

        The size of the batches passed into this method is configurable
        via environment variable by the calling application.
        """
        predictions = self.s2aff.predict([i.raw_affiliation for i in instances])
        return [self.convert_raw_prediction_to_Prediction(i) for i in predictions]
