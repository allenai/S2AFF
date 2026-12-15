import importlib
import logging
import subprocess
import sys
from contextlib import ExitStack
from unittest import mock

import pytest

import s2aff.model as model_module


@pytest.fixture(autouse=True)
def _restore_simpletransformers_level():
    st_logger = logging.getLogger("simpletransformers")
    level = st_logger.level
    yield
    st_logger.setLevel(level)


def _import_interface():
    for dep in ("torch", "simpletransformers", "s2aff.model", "s2aff.ror"):
        pytest.importorskip(dep, exc_type=ImportError)
    import pydantic

    if pydantic.VERSION.startswith("1."):
        return importlib.import_module("s2aff.timo.interface")
    # The TIMO image pins pydantic 1; import against pydantic.v1 so CI (pydantic 2) still runs these tests.
    with mock.patch.dict(sys.modules, {"pydantic": importlib.import_module("pydantic.v1")}):
        sys.modules.pop("s2aff.timo.interface", None)
        return importlib.import_module("s2aff.timo.interface")


def _load_with_mocks(cuda_available, cuda_init_error=None):
    interface = _import_interface()
    cuda = interface.torch.cuda
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(cuda, "is_available", return_value=cuda_available))
        stack.enter_context(mock.patch.object(cuda, "get_device_name", return_value="Fake GPU"))
        stack.enter_context(mock.patch.object(cuda, "init", side_effect=cuda_init_error))
        for name in ("RORIndex", "PairwiseRORLightGBMReranker", "S2AFF"):
            stack.enter_context(mock.patch.object(interface, name))
        ner = stack.enter_context(mock.patch.object(interface, "NERPredictor"))
        interface.Predictor(interface.PredictorConfig(), artifacts_dir="/nonexistent")
    return ner


def test_cpu_fallback_warns_with_reason(caplog):
    with caplog.at_level(logging.WARNING, logger="s2aff"):
        ner = _load_with_mocks(False, cuda_init_error=RuntimeError("driver too old"))
    assert ner.call_args.kwargs["use_cuda"] is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("CUDA unavailable" in m and "driver too old" in m for m in warnings)


def test_cuda_available_does_not_warn(caplog):
    with caplog.at_level(logging.INFO, logger="s2aff"):
        ner = _load_with_mocks(True)
    assert ner.call_args.kwargs["use_cuda"] is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("Fake GPU" in r.getMessage() for r in caplog.records)


def test_ner_model_is_loaded_silent():
    with mock.patch.object(model_module, "NERModel") as ner_model:
        model_module.NERPredictor(model_path="/nonexistent", use_cuda=False)
    assert ner_model.call_args.kwargs["args"]["silent"] is True


def test_importing_s2aff_leaves_simpletransformers_logger_alone():
    code = "import logging, s2aff; print(logging.getLogger('simpletransformers').level)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == str(logging.NOTSET)


def test_predictor_quiets_simpletransformers():
    logging.getLogger("simpletransformers").setLevel(logging.NOTSET)
    _load_with_mocks(True)
    assert logging.getLogger("simpletransformers.ner.ner_model").getEffectiveLevel() == logging.WARNING
