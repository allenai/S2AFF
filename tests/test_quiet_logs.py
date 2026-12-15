import logging
from contextlib import ExitStack
from unittest import mock

import pytest

import s2aff.model as model_module


def _load_with_mocks(cuda_available, cuda_init_error=None):
    interface = pytest.importorskip("s2aff.timo.interface", exc_type=ImportError)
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


def test_predictor_quiets_simpletransformers_but_import_does_not():
    st_logger = logging.getLogger("simpletransformers")
    child = logging.getLogger("simpletransformers.ner.ner_model")
    old_level = st_logger.level
    try:
        st_logger.setLevel(logging.NOTSET)
        import s2aff  # noqa: F401

        assert st_logger.level == logging.NOTSET
        _load_with_mocks(True)
        assert child.getEffectiveLevel() == logging.WARNING
    finally:
        st_logger.setLevel(old_level)
