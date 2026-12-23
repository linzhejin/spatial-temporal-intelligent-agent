"""Compare fixed route strategies under one frozen route context."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RouteComparisonDependencies:
    prepare_route_context: Callable[..., tuple[dict | None, dict | None]]
    plan_route: Callable[..., tuple[Any, Any]]
    strategy_labels: tuple[tuple[str, str], ...]
    data_version_for_graph: Callable[[Any], Any]
    current_road_condition_version: Callable[[list], Any]


def compare_routes(args: dict, context: dict | None, *, dependencies: RouteComparisonDependencies):
    """Plan and normalize strategy alternatives using one shared snapshot."""
    frozen_context, snapshot_error = dependencies.prepare_route_context(
        context, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None

    alternatives = []
    unavailable = []
    pareto_frontier = None
    start_name = end_name = None
    for strategy, label in dependencies.strategy_labels:
        route_args = dict(args)
        route_args["strategy"] = strategy
        route_args["_skip_pareto"] = True
        if strategy in {"flat", "greenery"}:
            route_args["include_pareto_frontier"] = True
            route_args["frontier_detour_cap"] = 1.25
        route, _artifact = dependencies.plan_route(route_args, frozen_context)
        if not isinstance(route, dict) or route.get("error"):
            reason = (
                route.get("message", "该策略暂时无法生成路线")
                if isinstance(route, dict)
                else "路线结果格式无效"
            )
            unavailable.append({"strategy": strategy, "label": label, "reason": reason})
            if (
                strategy in {"flat", "greenery"}
                and isinstance(route, dict)
                and route.get("error") == "route_search_incomplete"
            ):
                pareto_frontier = {
                    "status": "incomplete", "reason": reason,
                    "field_truth_verified": False,
                }
            continue
        if strategy in {"flat", "greenery"} and isinstance(route.get("pareto_frontier"), dict):
            pareto_frontier = route["pareto_frontier"]
        try:
            distance = float(route.get("recommended_length_m", route.get("distance_m")))
            if not math.isfinite(distance) or distance < 0:
                raise ValueError
        except (TypeError, ValueError):
            unavailable.append({"strategy": strategy, "label": label, "reason": "路线缺少有效距离"})
            continue
        if start_name is None:
            start_name, end_name = route.get("start_name"), route.get("end_name")
        duration = route.get("duration_min")
        try:
            duration = float(duration) if duration is not None else None
            if duration is not None and (not math.isfinite(duration) or duration < 0):
                duration = None
        except (TypeError, ValueError):
            duration = None
        alternatives.append({
            "strategy": strategy,
            "label": label,
            "distance_m": round(distance),
            "duration_min": round(duration, 1) if duration is not None else None,
            "slope_level_avg": route.get("slope_avg_recommended"),
            "scenery_level_avg": route.get("scenery_avg_recommended"),
            "greenery_level_avg": route.get("greenery_level_avg_recommended"),
            "greenery_ndvi_avg": route.get("greenery_ndvi_avg_recommended"),
            "greenery_coverage": route.get("greenery_coverage_recommended"),
            "weights": route.get("applied_weights"),
        })

    shortest = next((
        item["distance_m"] for item in alternatives if item["strategy"] == "shortest"
    ), None)
    for item in alternatives:
        delta = item["distance_m"] - shortest if shortest is not None else None
        item["distance_delta_from_shortest_m"] = delta
        item["detour_ratio"] = round(item["distance_m"] / shortest, 3) if shortest else None

    start_arg = args.get("start") if isinstance(args.get("start"), dict) else {}
    end_arg = args.get("end") if isinstance(args.get("end"), dict) else {}
    start_name = start_name or start_arg.get("name") or "起点"
    end_name = end_name or end_arg.get("name") or "终点"
    result = {
        "status": "unavailable" if not alternatives else "complete" if not unavailable else "partial",
        "start_name": start_name,
        "end_name": end_name,
        "mode": args.get("mode") or "walk",
        "alternatives": alternatives,
        "unavailable": unavailable,
        "pareto_frontier": pareto_frontier or {
            "status": "unavailable",
            "reason": "没有完成可独立核验的多目标路线搜索。",
            "field_truth_verified": False,
        },
        "evidence": {
            "data_version": dependencies.data_version_for_graph(
                frozen_context["_route_graph_snapshot"],
            ),
            "road_condition_version": dependencies.current_road_condition_version(
                frozen_context["_route_conditions_snapshot"],
            ),
            "geometry_crs": "GCJ-02",
            "distance_basis": "所选路线边的路网长度",
            "duration_basis": "速度模型估算，不含实时拥堵 ETA",
        },
        "comparison_basis": (
            "相同起终点、出行方式、硬约束、路网/路况与天气快照；距离按所选路网边计算，"
            "时间为估算值。"
        ),
        "selection_note": "此结果仅供比较，没有改变当前地图路线；用户选定策略后再单独规划。",
    }
    if not alternatives:
        result.update({
            "error": "route_comparison_unavailable",
            "message": "四种路线都无法生成，请检查起终点、出行方式和硬约束。",
        })
    return result, {"route_comparison": result}
