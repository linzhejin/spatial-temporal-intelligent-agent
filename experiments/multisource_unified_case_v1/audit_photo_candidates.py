"""Re-run the local construction model on the four historical survey photos.

This audit records candidate proposals only. It does not infer road closure,
location, time validity, or field accuracy, and it writes no product records.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PHOTO_DIR = ROOT / "output" / "experiments" / "scene_sources_audit" / "field_day4_images"
VALIDATION_ROOT = Path(os.environ.get("LUOJIA_VALIDATION_ROOT", r"D:\LuoJiaValidation"))
MODEL_DIR = VALIDATION_ROOT / "owlvit_onnx_int8_20261221_opset18"
RUNTIME = VALIDATION_ROOT / "construction_onnx_runtime_20261221" / "Scripts" / "python.exe"
OUTPUT_PATH = HERE / "image_candidate_inventory.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_summary(candidate: dict) -> dict:
    evidence = candidate.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    summary = evidence.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    return {
        "kind": candidate.get("kind"),
        "uncalibrated_score": candidate.get("confidence"),
        "model_label": summary.get("model_label"),
        "review_required": candidate.get("review_required"),
        "auto_publish": candidate.get("auto_publish"),
        "impact_on_road": summary.get("impact_on_road"),
    }


def build_inventory() -> dict:
    if not RUNTIME.is_file() or not (MODEL_DIR / "model.int8.onnx").is_file():
        raise RuntimeError("本地 OWL-ViT 模型或隔离运行环境缺失。")
    photos = sorted(PHOTO_DIR.glob("image*.jpeg"))
    if not photos:
        raise RuntimeError("未找到历史调研照片。")

    from vision.construction_assist import run_construction_assist

    entries = []
    for photo in photos:
        result = run_construction_assist(
            photo,
            model_dir=MODEL_DIR,
            runtime_python=RUNTIME,
            max_frame_pixels=12_500_000,
            deadline=time.monotonic() + 120,
            cancel_check=lambda: False,
        )
        if result.get("status") != "completed":
            raise RuntimeError(f"{photo.name} 推理未完成。")
        candidates = result.get("candidates")
        if not isinstance(candidates, list):
            raise RuntimeError(f"{photo.name} 返回的候选列表格式无效。")
        entries.append({
            "image": photo.name,
            "image_sha256": _sha256(photo),
            "status": result["status"],
            "candidate_count": len(candidates),
            "candidates": [_candidate_summary(row) for row in candidates],
            "model_revision": result.get("model_revision"),
            "model_sha256": result.get("model_sha256"),
            "runtime_backend": result.get("runtime_backend"),
        })

    model_ids = {
        (row["model_revision"], row["model_sha256"], row["runtime_backend"])
        for row in entries
    }
    if len(model_ids) != 1:
        raise RuntimeError("同一轮照片推理返回了不一致的模型或运行时身份。")
    return {
        "schema_version": "local-photo-candidate-inventory-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "four historical campus survey photos; local model inference",
        "model_revision": entries[0]["model_revision"],
        "model_sha256": entries[0]["model_sha256"],
        "runtime_backend": entries[0]["runtime_backend"],
        "score_semantics": "uncalibrated_detection_score",
        "images": entries,
        "limitations": [
            "candidate count is not detection accuracy; no independent image labels were supplied",
            "a visual candidate does not establish road binding, closure, direction, travel mode, or valid time",
            "all proposals remain subject to human review and are not published as road events",
            "inference is local and does not write to product databases or persistent event stores",
        ],
    }


def main() -> None:
    inventory = build_inventory()
    OUTPUT_PATH.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "model_revision": inventory["model_revision"],
        "images": [
            {"image": row["image"], "candidate_count": row["candidate_count"],
             "scores": [item["uncalibrated_score"] for item in row["candidates"]]}
            for row in inventory["images"]
        ],
        "limitations": inventory["limitations"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
