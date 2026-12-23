"""Campus object-detection evidence and claim-readiness checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vision.campus_detection_evaluation import validate_campus_detection_manifest
from vision.readiness_validation import _count, _json_file, _report_check


@dataclass(frozen=True, slots=True)
class CampusDetectionReadiness:
    check: dict
    accuracy_claim_ready: bool
    next_actions: tuple[str, ...]


def audit_campus_detection_readiness(
    manifest_path: Path | None,
    report_path: Path | None,
    detector: dict,
) -> CampusDetectionReadiness:
    """Validate detection artifacts and return their campus-claim gate."""
    actions: list[str] = []
    detection_issues: list[str] = []
    detection_value, detection_manifest_sha256 = _json_file(
        manifest_path,
        "detection_manifest", detection_issues,
    )
    detection_validated = None
    if manifest_path is not None and detection_value is not None:
        try:
            detection_validated = validate_campus_detection_manifest(detection_value)
        except ValueError as error:
            detection_issues.append(f"detection_manifest: {error}")
    detection_report_check, detection_report_value = _report_check(
        report_path,
        expected_task="campus_object_detection",
        manifest_sha256=detection_manifest_sha256,
        model_hashes={"detector": detector["sha256"]},
    )
    if detection_report_value is not None and detection_validated is not None:
        if detection_report_value.get("flight_group_count") != len(
                detection_validated["split_groups"]["test"]):
            detection_issues.append("report flight_group_count does not match manifest")
        if detection_report_value.get("image_count") != len(detection_validated["samples"]):
            detection_issues.append("report image_count does not match manifest")
    if manifest_path is None:
        detection_status = "missing"
        actions.append("人工标注独立测试航次中的行人和车辆，生成检测测试清单。")
    elif detection_issues:
        detection_status = "invalid"
    elif detector["status"] != "present" or detection_report_check["status"] != "ready":
        detection_status = "missing"
        if detector["status"] != "present":
            actions.append("准备可加载的校园行人车辆检测模型。")
        if detection_report_check["status"] == "missing":
            actions.append("在人工标注完成后运行校园检测评测，保存测试报告。")
    else:
        detection_status = "ready"
    if detection_report_check["status"] == "invalid":
        detection_issues.extend(detection_report_check["issues"])
        detection_status = "invalid"
    detection_split_groups = (detection_validated["split_groups"]["test"]
                              if detection_validated else [])
    detection_support = None
    if detection_report_value and isinstance(detection_report_value.get("groups"), dict):
        detection_support = {}
        for name in ("pedestrian", "vehicle"):
            tp = _count(detection_report_value["groups"].get(name), "tp")
            fn = _count(detection_report_value["groups"].get(name), "fn")
            if tp is None or fn is None:
                detection_issues.append(f"report has invalid {name} TP/FN counts")
            else:
                detection_support[name] = tp + fn
    if detection_issues:
        detection_status = "invalid"
    detection_claim_ready = (
        detection_status == "ready" and len(detection_split_groups) >= 3
        and all(detection_support and detection_support.get(name, 0) > 0
                for name in ("pedestrian", "vehicle"))
    )
    if detection_status == "ready" and not detection_claim_ready:
        actions.append("扩大检测测试集到至少 3 个独立校园航次，并确保行人、车辆均有人工标注正例。")
    detection_check = {
        "status": detection_status,
        "test_flight_count": len(detection_split_groups) if detection_validated else None,
        "test_ground_truth_support": detection_support,
        "report": detection_report_check,
        "issues": detection_issues,
        "accuracy_claim_ready": bool(detection_claim_ready),
    }
    return CampusDetectionReadiness(
        check=detection_check,
        accuracy_claim_ready=bool(detection_claim_ready),
        next_actions=tuple(actions),
    )
