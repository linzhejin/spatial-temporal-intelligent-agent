"""Assemble the compatibility response for deterministic chat fallback routes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from api.route_response import (
    RouteResponseDependencies,
    build_route_response_fields,
    build_route_steps,
    convert_route_response_coordinates,
    prepare_route_response_parts,
)


@dataclass(frozen=True)
class LegacyRouteResponseDependencies:
    route_response: RouteResponseDependencies
    generate_explanation: Callable[..., str]
    generate_suggestions: Callable[..., list]
    weather_public: Callable[[dict | None], dict | None]
    max_endpoint_snap_m: float
    route_condition_notices: Callable[..., tuple[list, Any]]
    get_routing_index: Callable[..., Any]
    build_route_state: Callable[..., dict]
    current_data_version: Callable[..., Any]
    current_road_condition_version: Callable[..., Any]
    normalize_timings: Callable[..., dict]
    success_response: Callable[..., Any]
    logger: Any
    perf_counter: Callable[[], float] = time.perf_counter


def build_legacy_chat_route_response(
    graph: Any,
    route_result: dict,
    *,
    query: str,
    intent_data: dict,
    start: dict,
    end: dict,
    end_poi: dict | None,
    constraints: dict,
    weights: dict,
    strategy: dict,
    travel_mode: str,
    weather_snapshot: dict | None,
    endpoint_access: dict,
    route_conditions: list,
    fallback_agent_ms: float,
    dependencies: LegacyRouteResponseDependencies,
):
    """Build the old chat API payload after a deterministic route succeeds."""
    response_started = dependencies.perf_counter()
    end_name = (end_poi.get("name") if end_poi else end.get("name")) or ""
    response_parts = prepare_route_response_parts(
        graph,
        route_result,
        travel_mode=travel_mode,
        end_name=end_name,
        dependencies=dependencies.route_response,
    )
    route_data_for_explainer = {
        "distance_m": route_result["recommended_length_m"],
        "shortest_distance_m": route_result["shortest_length_m"],
        "costs": response_parts.costs,
        "pois": response_parts.pois,
        "filter_status": route_result["filter_status"],
        "mode": travel_mode,
        "duration_min": route_result["duration_min"],
    }

    explanation = ""
    try:
        explanation = dependencies.generate_explanation(
            route_data_for_explainer,
            constraints,
            weights,
            intent_data.get("weight_source"),
        )
    except Exception:
        explanation = "已为您规划好路线。"

    weather_public = dependencies.weather_public(weather_snapshot)
    if weather_public and weather_public.get("advice"):
        explanation = (explanation + " " + weather_public["advice"]).strip()
    if any(item.get("status") == "unverified_long_connector" for item in endpoint_access.values()):
        explanation = (
            explanation
            + " 起点或终点离可规划道路较远，末端接驳尚未核实；建议在附近道路或校门重新选点。"
        ).strip()

    suggestions = []
    try:
        suggestions = dependencies.generate_suggestions(
            query, route_data_for_explainer, constraints, weights,
        )
    except Exception as error:
        dependencies.logger.warning("跟进建议生成异常: %s", error)

    response_parts = convert_route_response_coordinates(
        response_parts, dependencies.route_response,
    )
    response_parts = build_route_steps(
        response_parts,
        graph,
        route_result,
        travel_mode=travel_mode,
        end_name=end_name,
        dependencies=dependencies.route_response,
    )
    result = {
        "task_type": intent_data.get("task_type"),
        "start": start,
        "end": end,
        "constraints": constraints,
        "weights": weights,
        **build_route_response_fields(
            route_result,
            response_parts,
            weather=weather_public,
            endpoint_access=endpoint_access,
            max_snap_m=dependencies.max_endpoint_snap_m,
            strategy=strategy,
            mode=travel_mode,
        ),
        "explanation": explanation,
        "suggestions": suggestions,
    }
    result["route_events"], _ = dependencies.route_condition_notices(
        dependencies.get_routing_index(graph).for_mode(travel_mode).graph,
        route_conditions,
        travel_mode,
        response_parts.recommended_edges,
    )
    result["route_state"] = dependencies.build_route_state(
        route_kind="direct",
        original_query=query,
        start=start,
        end=end,
        travel_mode=travel_mode,
        hard_constraints=constraints,
        strategy=strategy,
        data_version=dependencies.current_data_version(graph),
        road_condition_version=dependencies.current_road_condition_version(route_conditions),
    )
    fallback_timings = dependencies.normalize_timings(
        route_result.get("timings_ms"), agent=fallback_agent_ms,
    )
    fallback_timings["response_build"] += (
        dependencies.perf_counter() - response_started
    ) * 1000
    result["timings_ms"] = dependencies.normalize_timings(fallback_timings)
    return dependencies.success_response(result)
