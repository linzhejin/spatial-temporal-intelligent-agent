import math
import subprocess
import sys

import numpy as np
import pytest

from vision.construction_model_child import _decode_predictions


def test_onnx_logits_are_mapped_to_original_image_coordinates():
    logits = np.asarray([[[3.0, 0.0, 0.0, 0.0, 0.0],
                          [0.0, 2.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    boxes = np.asarray([[[0.5, 0.5, 0.25, 0.5], [0.25, 0.5, 0.1, 0.2]]], dtype=np.float32)

    predictions = _decode_predictions(logits, boxes, width=1280, height=720)

    assert predictions[0]["label"] == "a photo of a construction barrier"
    assert predictions[0]["score"] == pytest.approx(1 / (1 + math.exp(-3)), abs=1e-6)
    assert predictions[0]["box"] == pytest.approx([480, 180, 800, 540])
    assert predictions[1]["label"] == "a photo of a traffic cone"
    assert predictions[1]["box"] == pytest.approx([256, 288, 384, 432])


def test_onnx_output_validation_rejects_malformed_or_nonfinite_values():
    with pytest.raises(ValueError, match="检测结果"):
        _decode_predictions(np.asarray([[[np.nan, 0.0]]]),
                            np.asarray([[[0.5, 0.5, 0.2, 0.2]]]), width=100, height=100)

    with pytest.raises(ValueError, match="检测结果"):
        _decode_predictions(np.zeros((1, 1, 2)), np.zeros((1, 2, 3)), width=100, height=100)


def test_importing_child_module_does_not_change_parent_transformers_setting():
    completed = subprocess.run(
        [sys.executable, "-c", (
            "import os; os.environ['USE_TORCH']='1'; "
            "import vision.construction_model_child; print(os.environ['USE_TORCH'])"
        )],
        check=True, capture_output=True, text=True, timeout=10,
    )

    assert completed.stdout.strip() == "1"
