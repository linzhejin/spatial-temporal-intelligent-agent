"""Verify and publish route alternatives produced by agent route tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolRouteAuditDependencies:
    route_variant: Callable[[dict, str], dict]
    duration_snapshot: Callable[[dict], tuple[bool, dict | None]]
    verify_route_result: Callable[..., dict]
    verify_ordered_route_result: Callable[..., dict]
    verify_display_geometry: Callable[..., dict]
    verification_failure_message: Callable[[dict, str], str]
    merge_display_geometry_check: Callable[..., None]


def audit_tool_route(
    graph: Any,
    payload: dict,
    context: dict,
    ordered_nodes: list,
    kind: str,
    *,
    dependencies: ToolRouteAuditDependencies,
) -> dict | None:
    """Verify route variants and normalize public Pareto-frontier fields."""
    reports = {}
    duration_context_available, weather_info = dependencies.duration_snapshot(context)
    for path_name in ("recommended", "shortest"):
        variant = dependencies.route_variant(payload, path_name)
        enforce_budgets = (
            path_name == "recommended"
            or payload.get("shortest_baseline_feasible") is not False
        )
        if kind == "direct":
            report = dependencies.verify_route_result(
                graph,
                variant,
                road_conditions=context.get("_route_conditions_snapshot"),
                expected_start_node=ordered_nodes[0],
                expected_end_node=ordered_nodes[-1],
                enforce_budgets=enforce_budgets,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
        else:
            report = dependencies.verify_ordered_route_result(
                graph,
                variant,
                road_conditions=context.get("_route_conditions_snapshot"),
                expected_nodes=ordered_nodes,
                enforce_budgets=enforce_budgets,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
        reports[path_name] = report
        if report["status"] != "pass":
            return {
                "error": (
                    "route_verification_unknown"
                    if report["status"] == "unknown"
                    else "route_verification_failed"
                ),
                "message": dependencies.verification_failure_message(
                    report,
                    "路线结果与当前路网、路况或通行约束无法核对，本次不展示路线。",
                ),
                "route_verification": {**report, "path": path_name},
            }
        for leg_index, leg in enumerate(variant.get("legs") or [variant], start=1):
            geometry = dependencies.verify_display_geometry(
                graph, leg.get("recommended_edge_ids"), leg.get("recommended"),
            )
            if geometry["status"] != "pass":
                issue_prefix = f"leg_{leg_index}:" if kind != "direct" else ""
                geometry_error = {
                    "status": geometry["status"],
                    "issues": [issue_prefix + issue for issue in geometry["issues"]],
                }
                dependencies.merge_display_geometry_check(report, geometry_error)
                return {
                    "error": (
                        "route_verification_unknown"
                        if geometry["status"] == "unknown"
                        else "route_verification_failed"
                    ),
                    "message": "路线画线与实际选用道路不一致，本次不展示路线。",
                    "route_verification": {**report, "path": path_name},
                }
        dependencies.merge_display_geometry_check(report)

    pareto = payload.get("pareto_frontier")
    pareto_public = None
    if kind == "direct" and isinstance(pareto, dict) and pareto.get("status") == "complete":
        raw_alternatives = pareto.get("alternatives")
        if not isinstance(raw_alternatives, list) or not raw_alternatives:
            return {
                "error": "route_frontier_verification_failed",
                "message": "多目标路线集合为空或结构无效，本次不展示路线比较。",
            }
        verified_alternatives = []
        for index, alternative in enumerate(raw_alternatives, start=1):
            if not isinstance(alternative, dict):
                return {
                    "error": "route_frontier_verification_failed",
                    "message": "多目标路线候选结构无效，本次不展示路线比较。",
                }
            variant = {
                "recommended_edge_ids": alternative.get("edges"),
                "recommended_length_m": alternative.get("distance_m"),
                "duration_min": alternative.get("duration_min"),
                "mode": payload.get("mode"),
                "route_state": payload.get("route_state"),
            }
            report = dependencies.verify_route_result(
                graph,
                variant,
                road_conditions=context.get("_route_conditions_snapshot"),
                expected_start_node=ordered_nodes[0],
                expected_end_node=ordered_nodes[-1],
                enforce_budgets=True,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
            if report["status"] != "pass":
                return {
                    "error": (
                        "route_verification_unknown"
                        if report["status"] == "unknown"
                        else "route_verification_failed"
                    ),
                    "message": dependencies.verification_failure_message(
                        report,
                        "一条多目标路线候选与当前路网、事件或约束无法核对，取消本次比较。",
                    ),
                    "route_verification": {**report, "path": f"pareto_{index}"},
                }
            verified_alternatives.append({
                "distance_m": round(float(alternative["distance_m"]), 1),
                "duration_min": round(float(alternative["duration_min"]), 1),
                "slope_step_burden_m": round(float(alternative["slope_step_burden_m"]), 1),
                "scenery_deficit_m": round(float(alternative["scenery_deficit_m"]), 1),
                "greenery_deficit_m": (
                    round(float(alternative["greenery_deficit_m"]), 1)
                    if alternative.get("greenery_deficit_m") is not None else None
                ),
                "greenery_level_avg": alternative.get("greenery_level_avg"),
                "greenery_ndvi_avg": alternative.get("greenery_ndvi_avg"),
                "greenery_coverage": alternative.get("greenery_coverage"),
                "unknown_annotation_m": round(float(alternative["unknown_annotation_m"]), 1),
                "outside_road_m": round(float(alternative["outside_road_m"]), 1),
                "field_truth_verified": False,
            })
        pareto_public = {
            "status": "complete",
            "algorithm": "exact_multiobjective_label_setting",
            "objective_names": pareto.get("objective_names", []),
            "frontier_size": int(pareto.get("frontier_size", len(verified_alternatives))),
            "representative_count": len(verified_alternatives),
            "labels_generated": int(pareto.get("labels_generated", 0)),
            "alternatives": verified_alternatives,
            "scope": "same_graph_condition_weather_snapshot_and_hard_constraints",
            "field_truth_verified": False,
        }
        reports["pareto_frontier"] = {
            "status": "pass", "candidate_count": len(verified_alternatives),
        }
        payload["pareto_frontier"] = pareto_public
    elif kind == "direct" and isinstance(pareto, dict):
        pareto_public = {
            "status": "incomplete",
            "reason": str(pareto.get("reason") or "多目标搜索未完成，未报告完整前沿。"),
            "objective_names": pareto.get("objective_names", []),
            "labels_generated": int(pareto.get("labels_generated", 0)),
            "field_truth_verified": False,
        }
        reports["pareto_frontier"] = {
            "status": "incomplete", "candidate_count": 0,
        }
        payload["pareto_frontier"] = pareto_public

    payload["route_verification"] = {
        "status": "pass", "scope": "internal_graph_and_event_snapshot",
        "data_version_scope": "graph_and_local_file_content", "field_truth_verified": False,
        "event_version": reports["recommended"].get("event_version"),
        "task_revision": context.get("task_revision"),
        "checks": {
            "recommended_route": {"status": reports["recommended"]["status"], "issues": []},
            "shortest_reference": {"status": reports["shortest"]["status"], "issues": []},
            "display_geometry": {"status": "pass", "issues": []},
            **({"pareto_frontier": reports["pareto_frontier"]}
               if "pareto_frontier" in reports else {}),
        },
        "violations": [], "unknowns": [],
        "paths": reports,
    }
    return None
