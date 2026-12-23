from pathlib import Path

import pytest

from tests.real_resources import experiment_resource, model_resource, validation_resource


@pytest.mark.parametrize(("resolver", "variable"), [
    (validation_resource, "WHU_VALIDATION_ROOT"),
    (model_resource, "WHU_MODELS_ROOT"),
    (experiment_resource, "WHU_EXPERIMENT_ROOT"),
])
def test_real_resource_roots_are_explicit_and_join_relative_paths(monkeypatch, resolver, variable):
    root = Path("/resource-root").resolve()
    monkeypatch.setenv(variable, str(root))

    result = resolver("models", "detector.onnx")

    assert result == root / "models" / "detector.onnx"


@pytest.mark.parametrize(("resolver", "variable"), [
    (validation_resource, "WHU_VALIDATION_ROOT"),
    (model_resource, "WHU_MODELS_ROOT"),
    (experiment_resource, "WHU_EXPERIMENT_ROOT"),
])
def test_real_resource_paths_explain_missing_root(monkeypatch, resolver, variable):
    monkeypatch.delenv(variable, raising=False)

    with pytest.raises(RuntimeError, match=variable):
        resolver("weights.onnx")


def test_real_resource_paths_reject_relative_roots(monkeypatch):
    monkeypatch.setenv("WHU_MODELS_ROOT", "models")

    with pytest.raises(RuntimeError, match="绝对路径"):
        model_resource("detector.onnx")
