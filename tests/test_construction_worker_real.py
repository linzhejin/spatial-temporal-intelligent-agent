"""Opt-in real-model worker check on historical campus photos, with fake storage.

No event is published, the stored timestamp is not treated as current, and no
accuracy or campus field-validation claim is made from this small sample.
"""
from pathlib import Path
import os

import pytest
from tests.real_resources import model_resource, validation_resource


@pytest.mark.skipif(os.getenv("RUN_REAL_CONSTRUCTION_WORKER") != "1", reason="explicit real-model opt-in")
@pytest.mark.parametrize("image_name", ["image1.jpeg", "image2.jpeg"])
def test_real_campus_image_runs_through_worker_without_publishing(monkeypatch, image_name):
    import config
    from storage import vision_repository
    from vision import worker
    from vision.engine import OnnxDetector
    from vision.construction_model_child import RUNTIME_VERSION, TOKENIZERS_VERSION, TRANSFORMERS_VERSION

    image_dir = Path("output/experiments/scene_sources_audit/field_day4_images").resolve()
    model_dir = validation_resource("owlvit_onnx_int8_20261221_opset18")
    runtime = validation_resource("construction_onnx_runtime_20261221", "Scripts", "python.exe")
    traffic_model = model_resource("visdrone-rtdetrv4-s.onnx")
    assert all(path.is_file() for path in (image_dir / image_name, model_dir / "model.int8.onnx",
                                           runtime, traffic_model))
    monkeypatch.setattr(config, "VISION_UPLOAD_DIR", str(image_dir))
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_ENABLED", True)
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_RUNTIME_PYTHON", str(runtime))
    job = {"job_id": "isolated-historical-photo", "purpose": "operational", "media_kind": "image",
           "media_path": image_name, "anchor_gcj": None, "camera_stabilized": False,
           "observation_regions": [], "checkpoint": None}
    stored = {}
    monkeypatch.setattr(vision_repository, "claim_next_job", lambda *_a, **_kw: job)
    monkeypatch.setattr(vision_repository, "get_job_cancel_state", lambda *_a: {"cancel_requested": False})
    monkeypatch.setattr(vision_repository, "update_job_progress", lambda *_a, **_kw: {"cancel_requested": False})
    monkeypatch.setattr(vision_repository, "heartbeat_job", lambda *_a: True)
    def finish(_db, _job, _worker, *, status, result=None, error=None):
        stored.update(status=status, result=result, error=error)
        return status
    monkeypatch.setattr(vision_repository, "finish_job", finish)
    detector = OnnxDetector(str(traffic_model))

    outcome = worker._process_next_job_unlocked("isolated", "test-worker", detector=detector)

    assert outcome["status"] == "needs_review", stored
    assert stored["result"]["construction_assistance"]["status"] == "completed"
    assert stored["result"]["construction_assistance"]["runtime_backend"] == "onnxruntime-cpu-dynamic-int8"
    assert stored["result"]["construction_assistance"]["runtime_version"] == RUNTIME_VERSION
    assert stored["result"]["construction_assistance"]["transformers_version"] == TRANSFORMERS_VERSION
    assert stored["result"]["construction_assistance"]["tokenizers_version"] == TOKENIZERS_VERSION
    assert stored["result"]["construction_assistance"]["torch_imported"] is False
    candidates = [item for item in stored["result"]["candidates"]
                  if item.get("kind") == "possible_construction"]
    assert candidates
    assert all(item["review_required"] is True and item["auto_publish"] is False for item in candidates)
    assert stored["result"]["safety"]["automatically_changes_routing"] is False
