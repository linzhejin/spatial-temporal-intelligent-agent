"""Read-only readiness audit for a campus UAV field evaluation."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from vision.campus_detection_readiness import audit_campus_detection_readiness
from vision.campus_event_readiness import audit_campus_event_readiness
from vision.campus_water_data import build_campus_flight_plan
from vision.campus_water_readiness import audit_visible_water_readiness
from vision.external_accident_readiness import _external_accident_check
from vision.readiness_validation import _asset, _json_file


def audit_campus_field_readiness(
    *,
    dataset_root: Path | None = None,
    flight_manifest: Path | None = None,
    detection_manifest: Path | None = None,
    detection_report: Path | None = None,
    event_manifest: Path | None = None,
    event_report: Path | None = None,
    external_accident_manifest: Path | None = None,
    external_accident_report: Path | None = None,
    visible_water_manifest: Path | None = None,
    visible_water_report: Path | None = None,
    detector_model: Path | None = None,
    accident_model: Path | None = None,
    flood_model: Path | None = None,
) -> dict:
    """Check source flights, reviewed labels, model files, and report provenance."""
    root = Path(dataset_root).resolve() if dataset_root is not None else None
    next_actions: list[str] = []
    checks: dict[str, dict] = {}

    flight_issues: list[str] = []
    flight_manifest_value, flight_manifest_sha256 = _json_file(
        Path(flight_manifest) if flight_manifest is not None else None,
        "flight_manifest", flight_issues,
    )
    flight_plan = None
    if flight_manifest is not None and flight_manifest_value is not None:
        if root is None or not root.is_dir():
            flight_issues.append("dataset_root: source dataset directory is missing")
        else:
            try:
                flight_plan = build_campus_flight_plan(flight_manifest_value, root)
            except (OSError, ValueError) as error:
                flight_issues.append(f"flight_manifest: {error}")
    if flight_manifest is None:
        flight_status = "missing"
        next_actions.append("整理真实校园航次清单，记录航次、地点、时间和原片路径。")
    else:
        flight_status = "ready" if flight_plan and not flight_issues else "invalid"
        if flight_status == "invalid":
            next_actions.append("修正航次清单或原片路径，直到每个训练、验证、测试航次都能通过校验。")
    flight_counts = ({split: len(values) for split, values in flight_plan["split_groups"].items()}
                     if flight_plan else None)
    flight_locations = [item["location"] for item in flight_plan["flights"]] if flight_plan else []
    dataset_name = str(flight_manifest_value.get("dataset") or "") if flight_manifest_value else ""
    campus_markers = ("whu", "wuhan", "武汉大学", "武大")
    explicitly_campus = any(marker in dataset_name.casefold() for marker in campus_markers) or any(
        any(marker in location.casefold() for marker in campus_markers)
        for location in flight_locations
    )
    checks["flight_inventory"] = {
        "status": flight_status,
        "dataset": dataset_name or None,
        "split_flight_counts": flight_counts,
        "campus_named_in_metadata": explicitly_campus,
        "issues": flight_issues,
    }
    if flight_status == "ready" and not explicitly_campus:
        next_actions.append("在航次清单的数据集名称或地点字段注明武汉大学校园，以区分公开样例。")

    detector_issues: list[str] = []
    detector = _asset(Path(detector_model) if detector_model is not None else None,
                      "detector_model", detector_issues)
    accident = _asset(Path(accident_model) if accident_model is not None else None,
                      "accident_model", [])
    flood = _asset(Path(flood_model) if flood_model is not None else None,
                   "flood_model", [])

    detection_readiness = audit_campus_detection_readiness(
        Path(detection_manifest) if detection_manifest is not None else None,
        Path(detection_report) if detection_report is not None else None,
        detector,
    )
    checks["object_detection"] = detection_readiness.check
    next_actions.extend(detection_readiness.next_actions)

    event_readiness = audit_campus_event_readiness(
        Path(event_manifest) if event_manifest is not None else None,
        Path(event_report) if event_report is not None else None,
        flight_status=flight_status,
        explicitly_campus=explicitly_campus,
        flight_plan=flight_plan,
        detector=detector,
        accident=accident,
        flood=flood,
    )
    next_actions.extend(event_readiness.next_actions)

    water_readiness = audit_visible_water_readiness(
        Path(visible_water_manifest) if visible_water_manifest is not None else None,
        Path(visible_water_report) if visible_water_report is not None else None,
        flood, campus_markers,
    )
    next_actions.extend(water_readiness.next_actions)
    checks["event_evaluation"] = event_readiness.check
    checks["models"] = {"detector": detector, "accident": accident, "flood": flood}

    external_accident, _ = _external_accident_check(
        Path(external_accident_manifest) if external_accident_manifest is not None else None,
        Path(external_accident_report) if external_accident_report is not None else None,
        detector_hash=detector["sha256"], accident_hash=accident["sha256"],
    )
    checks["external_accident_evaluation"] = external_accident
    if external_accident["status"] in {"missing", "not_met", "invalid"}:
        next_actions.append(
            "事故候选启用需补齐独立公开视频正例评测、来源与许可记录；公开指标只用于候选筛查，不代表校园精度。"
        )

    campus_field_data_present = flight_status == "ready" and explicitly_campus
    accuracy_claim_allowed = (
        campus_field_data_present
        and detection_readiness.accuracy_claim_ready
        and event_readiness.accuracy_claim_ready
        and ("flooding" not in event_readiness.event_kinds
             or water_readiness.check["status"] == "ready")
    )
    checks["visible_water_segmentation"] = water_readiness.check
    return {
        "task": "campus_uav_field_readiness",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campus_field_data_present": campus_field_data_present,
        "accuracy_claim_allowed": bool(accuracy_claim_allowed),
        "checks": checks,
        "next_actions": next_actions,
        "limitations": [
            "就绪审计只检查清单、人工标签、模型文件和报告来源一致性，不运行模型推理。",
            "公开数据和示例视频不能作为武汉大学校园效果证据。",
            "只有独立校园航次上的人工测试标签与对应评测报告齐备，才允许报告校园准确率。",
        ],
    }
