"""Campus event-manifest, report, and claim-readiness checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from vision.campus_event_metrics import audit_campus_event_metrics
from vision.event_evaluation import validate_event_manifest
from vision.readiness_validation import _json_file, _metric, _report_check


def _campus_event_flight_linkage(event_validated: dict | None, flight_plan: dict | None) -> dict:
    """Bind each campus event-test video to the exact registered test flight file."""
    issues: list[str] = []
    if event_validated is None or event_validated.get("task") != "campus_event_detection":
        return {"status": "missing", "linked_test_flight_count": 0, "issues": [
            "a validated campus_event_detection manifest is required",
        ]}
    if flight_plan is None:
        return {"status": "missing", "linked_test_flight_count": 0, "issues": [
            "a validated campus flight inventory is required",
        ]}

    campus_flights = {
        flight["flight_id"]: flight
        for flight in flight_plan["flights"] if flight["split"] == "test"
    }
    event_test_groups = set(event_validated["split_groups"]["test"])
    if event_test_groups != set(campus_flights):
        issues.append("event test groups do not match the validated campus test-flight inventory")

    linked: set[str] = set()
    for sample in event_validated["samples"]:
        group_id = sample["group_id"]
        flight = campus_flights.get(group_id)
        if flight is None:
            issues.append(f"sample {sample['sample_id']} does not match a validated campus flight")
            continue
        sample_video = PurePosixPath(sample["video"].replace("\\", "/")).as_posix()
        if sample_video != flight["video"] or sample["sample_id"] != flight["flight_id"]:
            issues.append(f"sample {sample['sample_id']} does not match a validated campus flight")
            continue
        if sample.get("source_sha256") != flight["source_sha256"]:
            issues.append(f"sample {sample['sample_id']} source hash does not match its campus flight")
            continue
        linked.add(group_id)

    return {
        "status": "ready" if not issues and linked == set(campus_flights) else "invalid",
        "linked_test_flight_count": len(linked),
        "issues": issues,
    }


@dataclass(frozen=True, slots=True)
class CampusEventReadiness:
    check: dict
    event_kinds: tuple[str, ...]
    accuracy_claim_ready: bool
    next_actions: tuple[str, ...]


def audit_campus_event_readiness(
    event_manifest: Path | None,
    event_report: Path | None,
    *,
    flight_status: str,
    explicitly_campus: bool,
    flight_plan: dict | None,
    detector: dict,
    accident: dict,
    flood: dict,
) -> CampusEventReadiness:
    """Validate campus event evidence and return its claim-readiness gate."""
    actions: list[str] = []
    event_issues: list[str] = []
    event_value, event_manifest_sha256 = _json_file(
        Path(event_manifest) if event_manifest is not None else None,
        "event_manifest", event_issues,
    )
    event_validated = None
    if event_manifest is not None and event_value is not None:
        try:
            event_validated = validate_event_manifest(event_value)
        except ValueError as error:
            event_issues.append(f"event_manifest: {error}")
    campus_flight_linkage = _campus_event_flight_linkage(event_validated, flight_plan)
    event_kinds = event_validated["event_kinds"] if event_validated else []
    event_model_hashes = {
        "detector": detector["sha256"],
        "accident": accident["sha256"] if "accident" in event_kinds else None,
        "flood": flood["sha256"] if "flooding" in event_kinds else None,
    }
    event_report_check, event_report_value = _report_check(
        Path(event_report) if event_report is not None else None,
        expected_task="campus_event_detection",
        manifest_sha256=event_manifest_sha256,
        model_hashes=event_model_hashes,
    )
    event_runtime_thresholds = None
    if event_report_value is not None and event_validated is not None:
        if event_report_value.get("test_group_count") != len(
                event_validated["split_groups"]["test"]):
            event_issues.append("report test_group_count does not match manifest")
        if event_report_value.get("sample_count") != len(event_validated["samples"]):
            event_issues.append("report sample_count does not match manifest")
        if event_report_value.get("event_kinds") != event_validated["event_kinds"]:
            event_issues.append("report event_kinds do not match manifest")
        reported_thresholds = event_report_value.get("thresholds")
        event_runtime_thresholds = {}
        specialized_event_kinds = {"accident", "flooding"}.intersection(event_kinds)
        if specialized_event_kinds and not isinstance(reported_thresholds, dict):
            event_issues.append("report thresholds are missing or invalid")
        elif isinstance(reported_thresholds, dict):
            if "accident" in event_kinds:
                value = _metric(reported_thresholds, "accident")
                if value is None or not 0 < value <= 1:
                    event_issues.append("accident decision threshold is missing or invalid")
                else:
                    event_runtime_thresholds["accident"] = value
            if "flooding" in event_kinds:
                area = _metric(reported_thresholds, "flood_min_area_ratio")
                probability_present = "flood_probability" in reported_thresholds
                probability_value = reported_thresholds.get("flood_probability")
                probability = (
                    None if probability_value is None
                    else _metric(reported_thresholds, "flood_probability")
                )
                if area is None or not 0 < area <= 1:
                    event_issues.append("flood minimum area threshold is missing or invalid")
                if (not probability_present or (probability_value is not None
                        and (probability is None or not 0 <= probability <= 1))):
                    event_issues.append("flood probability threshold is missing or invalid")
                if area is not None and 0 < area <= 1 and probability_present:
                    event_runtime_thresholds["flood_min_area_ratio"] = area
                    event_runtime_thresholds["flood_probability"] = probability
    missing_models = []
    if "accident" in event_kinds and accident["status"] != "present":
        missing_models.append("accident")
    if "flooding" in event_kinds and flood["status"] != "present":
        missing_models.append("flooding")
    if event_manifest is None:
        event_status = "missing"
        actions.append("按独立航次逐段复核视频，填写拥堵、人流、事故、积水类型和观察区域。")
    elif event_issues:
        event_status = "invalid"
    elif (detector["status"] != "present" or missing_models
          or event_report_check["status"] != "ready"):
        event_status = "missing"
        if missing_models:
            actions.append("准备并完成许可核查：" + "、".join(missing_models) + "候选模型。")
        if event_report_check["status"] == "missing":
            actions.append("使用已复核的视频清单运行事件级评测，按类型保存结果。")
    else:
        event_status = "ready"
    if event_report_check["status"] == "invalid":
        event_issues.extend(event_report_check["issues"])
        event_status = "invalid"
    event_test_groups = event_validated["split_groups"]["test"] if event_validated else []
    event_kind_test_groups = {kind: set() for kind in event_kinds}
    event_kind_positive_groups = {kind: set() for kind in event_kinds}
    if event_validated:
        for sample in event_validated["samples"]:
            group_id = sample["group_id"]
            for kind in sample["event_kinds"]:
                event_kind_test_groups[kind].add(group_id)
            for event in sample["events"]:
                event_kind_positive_groups[event["kind"]].add(group_id)

    event_metrics = audit_campus_event_metrics(
        event_report_value,
        event_validated,
        event_kinds,
        event_kind_test_groups,
        event_kind_positive_groups,
    )
    event_issues.extend(event_metrics.issues)
    event_counts = event_metrics.counts
    event_targets = event_metrics.targets
    event_intervals_ready = event_metrics.intervals_ready
    event_sample_details_ready = event_metrics.sample_details_ready


    event_claim_ready = (
        event_status == "ready" and len(event_test_groups) >= 3
        and all(event_counts and event_counts.get(kind, {}).get("tp") is not None
                and event_counts.get(kind, {}).get("fn") is not None
                and event_counts[kind]["tp"] + event_counts[kind]["fn"] > 0
                for kind in event_kinds)
        and all(event_targets and event_targets.get(kind, {}).get("met") is True
                for kind in event_kinds)
        and all(len(event_kind_test_groups.get(kind, set())) >= 3
                and len(event_kind_positive_groups.get(kind, set())) > 0
                for kind in event_kinds)
        and event_intervals_ready and event_sample_details_ready
    )
    if event_issues:
        event_status = "invalid"
        event_claim_ready = False
    if event_status == "ready" and not event_claim_ready:
        actions.append("每类要报告效果的事件至少覆盖 3 个独立校园航次，并包含人工确认的正例。")

    accident_target = event_targets.get("accident") if isinstance(event_targets, dict) else None
    campus_negative_safety_ready = bool(
        flight_status == "ready" and explicitly_campus
        and campus_flight_linkage["status"] == "ready"
        and event_status == "ready"
        and "accident" in event_kinds
        and event_kind_test_groups.get("accident", set())
        == set(event_validated["split_groups"]["test"] if event_validated else [])
        and isinstance(accident_target, dict)
        and accident_target.get("test_flight_count", 0) >= 3
        and accident_target.get("false_positive_count") == 0
    )
    if "accident" in event_kinds and not campus_negative_safety_ready:
        actions.append(
            "事故候选的校园零误报证据必须绑定至少 3 个已登记校园测试航次的原片路径和 SHA-256。"
        )
    event_check = {
        "status": event_status,
        "event_kinds": event_kinds,
        "thresholds": event_runtime_thresholds,
        "test_flight_count": len(event_test_groups) if event_validated else None,
        "test_ground_truth_counts": event_counts,
        "event_metric_targets": event_targets,
        "campus_negative_safety_ready": campus_negative_safety_ready,
        "campus_flight_linkage": campus_flight_linkage,
        "campus_link_issues": campus_flight_linkage["issues"],
        "missing_specialized_models": missing_models,
        "report": event_report_check,
        "issues": event_issues,
        "accuracy_claim_ready": bool(event_claim_ready),
    }
    return CampusEventReadiness(
        check=event_check,
        event_kinds=tuple(event_kinds),
        accuracy_claim_ready=bool(event_claim_ready),
        next_actions=tuple(actions),
    )
