"""Assemble the public route payload from a computed route result."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoutePayloadDependencies:
    environment_summary: Callable[..., dict[str, Any]]
    path_to_coords: Callable[..., list[Any]]
    coords_to_public: Callable[..., list[Any]]
    build_steps: Callable[..., list[dict[str, Any]]]
    pois_along_route: Callable[..., list[dict[str, Any]]]
    normalize_timings: Callable[..., dict[str, float]]
    speeds_kmh: dict[str, float]


def build_route_payload(
    graph,
    route_result: dict[str, Any],
    start_name: str,
    end_name: str,
    mode: str,
    *,
    dependencies: RoutePayloadDependencies,
    response_started: float | None = None,
) -> dict[str, Any]:
    """Convert a computed route into the existing frontend and agent schema."""
    if response_started is None:
        response_started = time.perf_counter()
    recommended_nodes = route_result["recommended"]
    shortest_nodes = route_result["shortest"]
    recommended_edges = route_result["recommended_edges"]
    shortest_edges = route_result["shortest_edges"]
    greenery_summary = dependencies.environment_summary(
        graph, recommended_nodes, recommended_edges,
    )
    payload = {
        "start_name": start_name,
        "end_name": end_name,
        "recommended": dependencies.coords_to_public(
            dependencies.path_to_coords(graph, recommended_nodes, recommended_edges)),
        "shortest": dependencies.coords_to_public(
            dependencies.path_to_coords(graph, shortest_nodes, shortest_edges)),
        "recommended_edge_ids": recommended_edges,
        "shortest_edge_ids": shortest_edges,
        "steps": dependencies.build_steps(
            graph, recommended_nodes, mode, end_name=end_name, route_edges=recommended_edges),
        "pois": dependencies.pois_along_route(graph, recommended_nodes),
        "filter_status": route_result["filter_status"],
        "overlap_rate": route_result["overlap_rate"],
        "recommended_length_m": route_result["recommended_length_m"],
        "shortest_length_m": route_result["shortest_length_m"],
        "distance_m": route_result["recommended_length_m"],
        "duration_min": route_result["duration_min"],
        "shortest_duration_min": route_result["shortest_duration_min"],
        "applied_weights": route_result.get("applied_weights"),
        "slope_avg_recommended": route_result.get("slope_avg_recommended"),
        "scenery_avg_recommended": route_result.get("scenery_avg_recommended"),
        "greenery_level_avg_recommended": (
            round(greenery_summary["greenery_level_avg"], 3)
            if greenery_summary["greenery_level_avg"] is not None else None
        ),
        "greenery_ndvi_avg_recommended": (
            round(greenery_summary["greenery_ndvi_avg"], 4)
            if greenery_summary["greenery_ndvi_avg"] is not None else None
        ),
        "greenery_coverage_recommended": round(
            greenery_summary["greenery_coverage"], 4,
        ),
        "degraded": route_result["degraded"],
        "length_capped": route_result["length_capped"],
        "hard_budget_fallback": route_result.get("hard_budget_fallback", False),
        "shortest_baseline_feasible": route_result.get("shortest_baseline_feasible", True),
        "mode": route_result["mode"],
        "speed_kmh": route_result.get("speed_kmh", dependencies.speeds_kmh.get(mode, 4.5)),
        "road_conditions_applied": route_result.get("road_conditions_applied"),
        "pareto_decision": route_result.get("pareto_decision"),
        "pareto_frontier": route_result.get("pareto_frontier"),
    }
    timings = dependencies.normalize_timings(route_result.get("timings_ms"))
    timings["response_build"] = round(
        timings["response_build"] + (time.perf_counter() - response_started) * 1000,
        3,
    )
    payload["timings_ms"] = dependencies.normalize_timings(timings)
    return payload
