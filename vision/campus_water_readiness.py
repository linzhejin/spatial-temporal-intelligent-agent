"""Campus visible-water dataset and evaluation readiness checks."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from vision.readiness_validation import (
    _count, _json_file, _metric, _sha256, _valid_cluster_interval,
)
from vision.specialized_evaluation import summarize_binary_counts, validate_split_manifest


@dataclass(frozen=True, slots=True)
class VisibleWaterReadiness:
    check: dict
    next_actions: tuple[str, ...]


def audit_visible_water_readiness(
    visible_water_manifest: Path | None,
    visible_water_report: Path | None,
    flood: dict,
    campus_markers: tuple[str, ...],
) -> VisibleWaterReadiness:
    """Validate manually labeled road-water evidence and return follow-up actions."""
    actions: list[str] = []
    water_issues: list[str] = []
    water_manifest_value, water_manifest_sha256 = _json_file(
        Path(visible_water_manifest) if visible_water_manifest is not None else None,
        "visible_water_manifest", water_issues,
    )
    water_report, _ = _json_file(
        Path(visible_water_report) if visible_water_report is not None else None,
        "visible_water_report", water_issues,
    )
    water_check = {"status": "missing", "file": None, "issues": []}
    water_test_groups = []
    water_test_samples = []
    if visible_water_manifest is not None and water_manifest_value is not None:
        try:
            validated_water_manifest = validate_split_manifest(
                water_manifest_value, task="visible_water_road_segmentation",
            )
            water_test_groups = validated_water_manifest["split_groups"]["test"]
            water_test_samples = validated_water_manifest["samples"]
            if water_manifest_value.get("label_source") != "manual":
                water_issues.append("visible-water manifest label_source must be manual")
            if water_manifest_value.get("annotation_pending") is True:
                water_issues.append("visible-water manifest still has annotation_pending")
            if water_manifest_value.get("split_unit") != "flight_id":
                water_issues.append("visible-water split_unit must be flight_id")
        except ValueError as error:
            water_issues.append(f"visible_water_manifest: {error}")
    elif visible_water_report is not None:
        water_issues.append("visible_water_manifest is required to verify report provenance")
    if visible_water_report is not None:
        water_report_path = Path(visible_water_report)
        if water_report is None:
            water_check = {
                "status": "invalid", "file": str(water_report_path), "issues": water_issues,
            }
        else:
            water_report_issues = []
            water_report_issues.extend(water_issues)
            if water_report.get("task") != "visible_water_road_segmentation":
                water_report_issues.append("task")
            if (water_manifest_sha256 is None
                    or water_report.get("manifest_sha256") != water_manifest_sha256):
                water_report_issues.append("manifest_sha256")
            if (flood["sha256"] is None
                    or water_report.get("model_sha256") != flood["sha256"]):
                water_report_issues.append("model_sha256")
            if water_report.get("split") != "test":
                water_report_issues.append("split")
            if (water_manifest_value is not None
                    and water_report.get("sample_count") != len(
                        water_manifest_value.get("samples", [])
                    )):
                water_report_issues.append("sample_count does not match manifest")
            if (len(water_test_groups) < 3
                    or water_report.get("test_group_count") != len(water_test_groups)):
                water_report_issues.append("at least 3 flight-disjoint test groups")
            if water_report.get("dataset") is None or not any(
                marker in str(water_report.get("dataset")).casefold()
                for marker in campus_markers
            ):
                water_report_issues.append("campus dataset identity")
            water_metrics = water_report.get("metrics")
            water_iou = water_metrics.get("iou") if isinstance(water_metrics, dict) else None
            if _metric(water_metrics, "iou") is None or _metric(water_metrics, "iou") < 0.60:
                water_report_issues.append("road-region IoU target 0.60")
            if isinstance(water_metrics, dict):
                if water_metrics.get("sample_count") != len(water_test_samples):
                    water_report_issues.append("water metric sample_count does not match manifest")
                if water_metrics.get("flight_count") != len(water_test_groups):
                    water_report_issues.append("water metric flight_count does not match manifest")
                water_counts = {
                    key: _count(water_metrics, key) for key in ("tp", "fp", "fn")
                }
                if any(value is None for value in water_counts.values()):
                    water_report_issues.append("water metric counts are missing or invalid")
                else:
                    expected_iou = summarize_binary_counts(**water_counts)["iou"]
                    reported_iou = _metric(water_metrics, "iou")
                    if (expected_iou is None or reported_iou is None
                            or not math.isclose(reported_iou, expected_iou,
                                                rel_tol=0, abs_tol=1e-6)):
                        water_report_issues.append("water IoU does not match counts")
                water_interval = water_metrics.get("group_bootstrap_95_ci_iou")
                if not _valid_cluster_interval(
                        water_interval, expected_group_count=len(water_test_groups)):
                    water_report_issues.append("visible-water report missing or invalid confidence interval")

                sample_ids = {
                    str(sample.get("sample_id") or Path(sample["image"]).stem): sample
                    for sample in water_test_samples
                }
                sample_rows = water_metrics.get("per_sample")
                if (not isinstance(sample_rows, list)
                        or any(not isinstance(row, dict) for row in sample_rows)
                        or {str(row.get("sample_id") or "") for row in sample_rows}
                        != set(sample_ids)
                        or len({str(row.get("sample_id") or "") for row in sample_rows})
                        != len(sample_rows)):
                    water_report_issues.append("visible-water report missing per-sample diagnostics")
                else:
                    sample_counts_by_group = {}
                    sample_states_by_group = {}
                    sample_diagnostics_ready = True
                    for row in sample_rows:
                        sample_id = str(row.get("sample_id") or "")
                        sample = sample_ids[sample_id]
                        counts = {key: _count(row, key) for key in ("tp", "fp", "fn")}
                        group_id = str(sample.get("group_id") or "")
                        if (row.get("group_id") != group_id
                                or any(value is None for value in counts.values())
                                or not isinstance(row.get("negative_sample"), bool)
                                or not isinstance(row.get("false_alarm"), bool)
                                or (row.get("false_alarm") and not row.get("negative_sample"))):
                            sample_diagnostics_ready = False
                            continue
                        group_counts = sample_counts_by_group.setdefault(
                            group_id, {"tp": 0, "fp": 0, "fn": 0},
                        )
                        group_states = sample_states_by_group.setdefault(
                            group_id, {"negative_samples": [], "sample_false_alarms": []},
                        )
                        group_states["negative_samples"].append(row["negative_sample"])
                        group_states["sample_false_alarms"].append(row["false_alarm"])
                        for key, value in counts.items():
                            group_counts[key] += value
                    if not sample_diagnostics_ready:
                        water_report_issues.append("visible-water report has invalid per-sample diagnostics")
                    else:
                        total_counts = {
                            key: sum(row[key] for row in sample_counts_by_group.values())
                            for key in ("tp", "fp", "fn")
                        }
                        if any(_count(water_metrics, key) != value
                               for key, value in total_counts.items()):
                            water_report_issues.append("water totals do not match per-sample diagnostics")
                        for group_id, counts in sample_counts_by_group.items():
                            reported = (water_metrics.get("per_group", {}).get(group_id)
                                        if isinstance(water_metrics.get("per_group"), dict) else None)
                            if (not isinstance(reported, dict)
                                    or any(_count(reported, key) != value
                                           for key, value in counts.items())):
                                water_report_issues.append(
                                    f"water flight totals do not match per-sample diagnostics: {group_id}"
                                )
                            else:
                                states = sample_states_by_group[group_id]
                                expected_negative_flight = all(states["negative_samples"])
                                expected_false_alarm = (
                                    expected_negative_flight and any(states["sample_false_alarms"])
                                )
                                if (reported.get("negative_flight") != expected_negative_flight
                                        or reported.get("false_alarm") != expected_false_alarm):
                                    water_report_issues.append(
                                        "water flight diagnostics do not match per-sample diagnostics: "
                                        f"{group_id}"
                                    )
            water_group_metrics = (
                water_metrics.get("per_group") if isinstance(water_metrics, dict) else None
            )
            if not isinstance(water_group_metrics, dict):
                water_report_issues.append("per-flight water metrics")
            elif set(water_group_metrics) != set(water_test_groups):
                water_report_issues.append("per-flight metrics do not match manifest")
            else:
                has_positive_flight = any(
                    isinstance(row, dict) and row.get("negative_flight") is False
                    for row in water_group_metrics.values()
                )
                has_negative_flight = any(
                    isinstance(row, dict) and row.get("negative_flight") is True
                    for row in water_group_metrics.values()
                )
                if not has_positive_flight or not has_negative_flight:
                    water_report_issues.append("test set requires positive and negative water flights")
                for group_id, row in water_group_metrics.items():
                    if (not isinstance(row, dict)
                            or not isinstance(row.get("negative_flight"), bool)
                            or not isinstance(row.get("false_alarm"), bool)
                            or (row.get("false_alarm") and not row.get("negative_flight"))):
                        water_report_issues.append(
                            f"invalid positive/negative water flight diagnostics: {group_id}"
                        )
                negative_rows = [row for row in water_group_metrics.values()
                                 if isinstance(row, dict) and row.get("negative_flight") is True]
                expected_false_alarm_rate = (
                    sum(bool(row.get("false_alarm")) for row in negative_rows) / len(negative_rows)
                    if negative_rows else None
                )
                reported_false_alarm_rate = _metric(
                    water_metrics, "negative_flight_false_alarm_rate",
                )
                if (expected_false_alarm_rate is None
                        or reported_false_alarm_rate is None
                        or not math.isclose(reported_false_alarm_rate, expected_false_alarm_rate,
                                            rel_tol=0, abs_tol=1e-6)):
                    water_report_issues.append("negative-flight false-alarm rate is missing or inconsistent")
            water_check = {
                "status": "ready" if not water_report_issues else "invalid",
                "file": str(water_report_path.resolve()),
                "sha256": _sha256(water_report_path),
                "iou": water_iou,
                "iou_target": 0.60,
                "test_flight_count": len(water_test_groups),
                "issues": water_report_issues,
            }
    if visible_water_report is None:
        if water_issues:
            water_check = {
                "status": "invalid",
                "file": str(Path(visible_water_manifest).resolve())
                if visible_water_manifest is not None else None,
                "issues": water_issues,
            }
        actions.append("用人工标注的独立校园航次评测道路可见水体分割，并报告路面 IoU。")
    elif water_check["status"] != "ready":
        water_issues.extend(water_check["issues"])
        actions.append("积水评测须使用校园测试航次、匹配权重和道路区域标注，并达到 IoU 0.60。")
    return VisibleWaterReadiness(check=water_check, next_actions=tuple(actions))
