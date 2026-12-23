"""Metrics for route prefixes shared by counterfactual route alternatives."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from agents import conditional_execution


@dataclass(frozen=True)
class ConditionalRouteMetricDependencies:
    """Routing services needed to measure a shared route prefix."""

    get_routing_index: Callable[[Any], Any]
    temporal_routing: Any


def conditional_prefix_durations(routes_by_label, contexts_by_label, *, dependencies):
    """Estimate shared-prefix time using each branch's frozen evidence snapshot."""
    routes = [item["route"] for item in routes_by_label]
    prefix = conditional_execution.common_prefix(routes)
    durations = {}
    for item in routes_by_label:
        label = item["label"]
        route = item["route"]
        context = contexts_by_label[label]
        graph = context.get("_route_graph_snapshot")
        mode = route.get("mode")
        if graph is None or mode not in {"walk", "bike", "drive"}:
            raise conditional_execution.ConditionalPolicyError(
                "缺少条件策略所需的路网或出行方式快照。"
            )
        mode_graph = dependencies.get_routing_index(graph).for_mode(mode).graph
        weather_snapshot = context.get("_route_weather_snapshot")
        weather_info = weather_snapshot.get("live") if isinstance(weather_snapshot, dict) else None
        try:
            penalties = dependencies.temporal_routing._duration_penalties(
                mode_graph,
                context.get("_route_conditions_snapshot") or [],
                mode,
                weather_info,
            )
            durations[label] = sum(
                dependencies.temporal_routing._edge_duration_seconds(
                    mode_graph, edge, mode, penalties,
                )
                for edge in prefix
            )
        except Exception as exc:
            raise conditional_execution.ConditionalPolicyError(
                "无法用当前路线与路况快照估算共同路段的时间。"
            ) from exc
    return durations


def conditional_prefix_distance_m(routes_by_label, contexts_by_label, *, dependencies):
    """Measure the common directed prefix using its frozen graph snapshot."""
    prefix = conditional_execution.common_prefix(
        [item["route"] for item in routes_by_label]
    )
    if not prefix:
        return 0.0
    first = routes_by_label[0]
    context = contexts_by_label[first["label"]]
    graph = context.get("_route_graph_snapshot")
    mode = first["route"].get("mode")
    if graph is None or mode not in {"walk", "bike", "drive"}:
        raise conditional_execution.ConditionalPolicyError(
            "缺少共同路段距离核算所需的路网快照。"
        )
    mode_graph = dependencies.get_routing_index(graph).for_mode(mode).graph
    total_m = 0.0
    for u, v, key in prefix:
        edge = mode_graph.get_edge_data(u, v, key)
        if not isinstance(edge, dict):
            raise conditional_execution.ConditionalPolicyError(
                "共同路段无法在冻结路网快照中定位。"
            )
        try:
            length_m = float(edge.get("length"))
        except (TypeError, ValueError):
            raise conditional_execution.ConditionalPolicyError(
                "共同路段缺少有效的路网长度。"
            ) from None
        if not math.isfinite(length_m) or length_m <= 0:
            raise conditional_execution.ConditionalPolicyError("共同路段长度无效。")
        total_m += length_m
    return total_m


def conditional_route_option(route):
    """Return verified fields needed to render or execute one route branch."""
    fields = (
        "start", "end", "mode", "route_kind", "route_state", "recommended",
        "steps", "duration_min", "distance_m", "recommended_length_m",
        "shortest", "shortest_length_m", "shortest_baseline_feasible",
        "strategy", "explanation", "via", "legs", "route_events",
        "endpoint_access",
    )
    if not isinstance(route, dict) or not isinstance(route.get("route_state"), dict):
        raise ValueError("条件路线缺少可执行的已核验路线状态。")
    return {key: deepcopy(route[key]) for key in fields if key in route}
