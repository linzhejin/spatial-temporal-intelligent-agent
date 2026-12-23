"""Shared route geometry and response fields for the legacy HTTP endpoints."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable


@dataclass(frozen=True)
class RouteResponseDependencies:
    path_to_coords: Callable[..., list[dict[str, Any]]]
    compute_route_costs: Callable[..., dict[str, Any]]
    find_pois_along_route: Callable[..., list[dict[str, Any]]]
    coords_to_gcj: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    build_steps_gcj: Callable[..., list[dict[str, Any]]]


@dataclass(frozen=True)
class RouteResponseParts:
    recommended_coords: list[dict[str, Any]]
    shortest_coords: list[dict[str, Any]]
    recommended_edges: list[Any]
    shortest_edges: list[Any]
    steps: list[dict[str, Any]] | None
    costs: dict[str, Any]
    pois: list[dict[str, Any]]
    resolved_weights: dict[str, Any]


def prepare_route_response_parts(
    graph,
    route_result: dict[str, Any],
    *,
    travel_mode: str,
    end_name: str,
    dependencies: RouteResponseDependencies,
) -> RouteResponseParts:
    """Convert one computed route into the shared path and metric payload parts."""
    recommended_nodes = route_result["recommended"]
    shortest_nodes = route_result["shortest"]
    recommended_edges = route_result["recommended_edges"]
    shortest_edges = route_result["shortest_edges"]
    resolved_weights = route_result["applied_weights"]
    recommended_coords = dependencies.path_to_coords(graph, recommended_nodes, recommended_edges)
    shortest_coords = dependencies.path_to_coords(graph, shortest_nodes, shortest_edges)
    costs = dependencies.compute_route_costs(
        graph,
        recommended_nodes,
        resolved_weights,
        route_result.get("max_len", 0.0),
        recommended_edges,
    )
    pois = dependencies.find_pois_along_route(graph, recommended_nodes)
    return RouteResponseParts(
        recommended_coords=recommended_coords,
        shortest_coords=shortest_coords,
        recommended_edges=recommended_edges,
        shortest_edges=shortest_edges,
        steps=None,
        costs=costs,
        pois=pois,
        resolved_weights=resolved_weights,
    )


def convert_route_response_coordinates(
    parts: RouteResponseParts,
    dependencies: RouteResponseDependencies,
) -> RouteResponseParts:
    """Convert road-network coordinates for the map display boundary."""
    return replace(
        parts,
        recommended_coords=dependencies.coords_to_gcj(parts.recommended_coords),
        shortest_coords=dependencies.coords_to_gcj(parts.shortest_coords),
    )


def build_route_steps(
    parts: RouteResponseParts,
    graph,
    route_result: dict[str, Any],
    *,
    travel_mode: str,
    end_name: str,
    dependencies: RouteResponseDependencies,
) -> RouteResponseParts:
    """Attach spoken turn-by-turn instructions after route geometry is ready."""
    return replace(
        parts,
        steps=dependencies.build_steps_gcj(
            graph, route_result["recommended"], travel_mode,
            end_name=end_name, route_edges=parts.recommended_edges,
        ),
    )


def build_route_response_fields(
    route_result: dict[str, Any],
    parts: RouteResponseParts,
    *,
    weather: dict[str, Any] | None,
    endpoint_access: dict[str, Any],
    max_snap_m: float,
    strategy: dict[str, Any],
    mode: str,
    road_condition_version: str | None = None,
    include_road_condition_version: bool = False,
) -> dict[str, Any]:
    """Build response fields shared by `/route` and the chat compatibility path."""
    if parts.steps is None:
        raise ValueError("route steps must be built before the response")
    response = {
        "recommended": parts.recommended_coords,
        "shortest": parts.shortest_coords,
        "recommended_edge_ids": parts.recommended_edges,
        "shortest_edge_ids": parts.shortest_edges,
        "steps": parts.steps,
        "costs": parts.costs,
        "pois": parts.pois,
        "filter_status": route_result["filter_status"],
        "overlap_rate": route_result["overlap_rate"],
        "recommended_length_m": route_result["recommended_length_m"],
        "shortest_length_m": route_result["shortest_length_m"],
        "length_capped": route_result["length_capped"],
        "hard_budget_fallback": route_result.get("hard_budget_fallback", False),
        "shortest_baseline_feasible": route_result.get("shortest_baseline_feasible", True),
        "degraded": route_result["degraded"],
        "distance_m": route_result["recommended_length_m"],
        "shortest_distance_m": route_result["shortest_length_m"],
        "applied_weights": route_result.get("applied_weights", parts.resolved_weights),
        "degraded_count": route_result.get("degraded_count", 0),
        "mode": mode,
        "duration_min": route_result["duration_min"],
        "shortest_duration_min": route_result["shortest_duration_min"],
        "speed_kmh": route_result["speed_kmh"],
        "road_conditions_applied": route_result.get("road_conditions_applied", 0),
        "weather_applied": route_result.get("weather_applied", False),
        "weather": weather,
        "endpoint_access": {**endpoint_access, "max_snap_m": max_snap_m},
        "strategy": strategy,
    }
    if include_road_condition_version:
        response["road_condition_version"] = road_condition_version
    return response
