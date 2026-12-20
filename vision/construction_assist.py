"""Optional, supervised construction-object proposals for human review."""
from __future__ import annotations

import time
from pathlib import Path

from vision.assisted_image_supervisor import run_supervised_assisted_image
from vision.construction_candidates import construction_candidates
from vision.construction_model_child import MODEL_REVISION, MODEL_SHA256


def run_construction_assist(media_path, *, model_dir, runtime_python,
                            max_frame_pixels, deadline, cancel_check, command=None):
    """Run local model; output remains image evidence, never an event decision."""
    model = Path(model_dir)
    runtime = Path(runtime_python)
    if not runtime.is_file() or not (model / "model.safetensors").is_file():
        raise RuntimeError("施工识别环境或模型未配置")
    if time.monotonic() >= deadline:
        raise TimeoutError("施工图片分析已超时")
    request = {"media_path": str(media_path), "model_dir": str(model),
               "runtime_python": str(runtime), "max_frame_pixels": int(max_frame_pixels)}
    command = command or [str(runtime), "-m", "vision.construction_model_child"]
    raw = run_supervised_assisted_image(request, deadline=deadline, cancel_check=cancel_check,
                                        command=command)
    if raw.get("model_revision") != MODEL_REVISION or raw.get("model_sha256") != MODEL_SHA256:
        raise ValueError("施工识别模型身份无法核实")
    candidates = construction_candidates(raw.get("predictions"), width=raw.get("width"),
        height=raw.get("height"), model_revision=MODEL_REVISION)
    return {"status": "completed", "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
            "candidate_count": len(candidates), "candidates": candidates,
            "field_validated": False, "requires_human_review": True}
