import hashlib
import sys
import time

import pytest

from vision.construction_assist import run_construction_assist
from vision.construction_model_child import (
    MODEL_BASE_SHA256, MODEL_FILENAME, MODEL_REVISION, MODEL_SHA256, RUNTIME_VERSION,
    TOKENIZERS_VERSION, TRANSFORMERS_VERSION,
)


def _config(tmp_path):
    (tmp_path / MODEL_FILENAME).write_bytes(b"fixture")
    return {"model_dir": tmp_path, "runtime_python": sys.executable,
            "max_frame_pixels": 100_000, "deadline": time.monotonic() + 10,
            "cancel_check": lambda: False}


def _command(*, model_hash=MODEL_SHA256, runtime_version=RUNTIME_VERSION,
             transformers_version=TRANSFORMERS_VERSION, tokenizers_version=TOKENIZERS_VERSION):
    source = (
        "import json, pathlib, sys; "
        "request=json.loads(pathlib.Path(sys.argv[-1]).read_text(encoding='utf-8')); "
        f"result={{'model_revision':{MODEL_REVISION!r},'model_sha256':{model_hash!r},"
        f"'model_base_sha256':{MODEL_BASE_SHA256!r},"
        f"'runtime_version':{runtime_version!r},"
        f"'transformers_version':{transformers_version!r},"
        f"'tokenizers_version':{tokenizers_version!r},"
        "'runtime_backend':'onnxruntime-cpu-dynamic-int8','torch_imported':False,"
        "'width':100,'height':100,'predictions':[{'label':'cone','score':0.5,'box':[1,2,20,30]}]}; "
        "pathlib.Path(request['response_path']).write_text(json.dumps({'status':'ok','result':result}),encoding='utf-8')"
    )
    return [sys.executable, "-c", source]


def test_supervised_assist_returns_review_only_candidate(tmp_path):
    result = run_construction_assist("test-image", **_config(tmp_path), command=_command())
    assert result["candidate_count"] == 1
    assert result["field_validated"] is False
    assert result["candidates"][0]["auto_publish"] is False
    assert result["model_base_sha256"] == MODEL_BASE_SHA256


def test_supervised_assist_refuses_unidentified_model(tmp_path):
    with pytest.raises(ValueError, match="模型身份"):
        run_construction_assist("test-image", **_config(tmp_path), command=_command(model_hash="wrong"))


def test_supervised_assist_refuses_unpinned_runtime_version(tmp_path):
    with pytest.raises(ValueError, match="模型身份"):
        run_construction_assist("test-image", **_config(tmp_path),
                                command=_command(runtime_version="1.20.1"))


def test_supervised_assist_refuses_unpinned_tokenizer_stack(tmp_path):
    with pytest.raises(ValueError, match="模型身份"):
        run_construction_assist("test-image", **_config(tmp_path),
                                command=_command(transformers_version="4.57.0"))


def test_all_model_runtime_files_are_verified_before_inference(tmp_path):
    from vision.construction_model_child import _verify_model_files

    path = tmp_path / "config.json"
    path.write_bytes(b"correct")
    expected = {"config.json": hashlib.sha256(b"correct").hexdigest()}
    _verify_model_files(tmp_path, expected)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="模型文件"):
        _verify_model_files(tmp_path, expected)


def test_worker_adds_proposals_for_operational_images_but_not_trial_or_video(monkeypatch):
    import config
    from vision.worker import _add_construction_assistance

    monkeypatch.setattr(config, "VISION_CONSTRUCTION_ENABLED", True)
    calls = []
    proposal = {"kind": "possible_construction", "review_required": True, "auto_publish": False}
    def runner(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "completed", "candidate_count": 1, "candidates": [proposal],
                "field_validated": False, "requires_human_review": True}

    result = {"candidates": []}
    _add_construction_assistance({"purpose": "operational", "media_kind": "image"}, result,
                                 "image.jpg", deadline=time.monotonic()+10,
                                 cancel_check=lambda: False, runner=runner)
    assert result["candidates"] == [proposal]
    assert result["construction_assistance"]["status"] == "completed"
    assert "candidates" not in result["construction_assistance"]
    for job in ({"purpose": "trial", "media_kind": "image"},
                {"purpose": "operational", "media_kind": "video"}):
        _add_construction_assistance(job, {}, "image.jpg", deadline=time.monotonic()+10,
                                     cancel_check=lambda: False, runner=runner)
    assert len(calls) == 1


def test_worker_reports_construction_failure_instead_of_claiming_no_detection(monkeypatch):
    import config
    from vision.worker import _add_construction_assistance

    monkeypatch.setattr(config, "VISION_CONSTRUCTION_ENABLED", True)
    def broken(*_args, **_kwargs):
        raise RuntimeError("failure")
    result = {"candidates": []}
    _add_construction_assistance({"purpose": "operational", "media_kind": "image"}, result,
                                 "image.jpg", deadline=time.monotonic()+10,
                                 cancel_check=lambda: False, runner=broken)
    assert result["construction_assistance"]["status"] == "failed"
    assert result["candidates"] == []


def test_construction_inference_requires_the_shared_worker_capacity_lock(monkeypatch):
    import config
    from vision.worker import _requires_vision_capacity_lock

    monkeypatch.setattr(config, "VISION_TRIAL_ENABLED", False)
    monkeypatch.setattr(config, "VISION_FLOOD_ENABLED", False)
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_ENABLED", True)
    assert _requires_vision_capacity_lock() is True
