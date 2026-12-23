"""Route-focused preflight dispatch before the planner starts a model turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from agents import map_coordinate_route
from agents import place_route_edit_flow
from agents import place_route_followup_flow
from agents import place_route_named_via_flow


@dataclass(frozen=True)
class PlannerRoutePreflightDependencies:
    """Current-turn hooks used by the ordered route preflight flows."""

    max_via_points: int
    route_weather: Callable[..., Any]
    execute_tool: Callable[..., Any]
    normalize_timings: Callable[..., Any]
    build_route_message: Callable[..., Any]
    road_condition_feedback: Callable[..., Any]
    route_verification_failure_response: Callable[..., Any]
    add_route_weather: Callable[..., Any]
    named_destination_followup: Callable[..., Any]
    explicit_start_name: Callable[..., Any]
    continuation_start: Callable[..., Any]
    recommendation_near_reference_from_text: Callable[..., Any]
    ordered_via_request: Callable[..., Any]
    named_via_request: Callable[..., Any]
    find_poi_ambiguous: Callable[..., Any]
    place_request_state: Callable[..., Any]
    detect_strategy_hint: Callable[..., Any]
    explicit_route_edit: Callable[..., Any]
    replan_tool_request: Callable[..., Any]
    ordered_spatial_reference_unverified: Callable[[str], bool]


def handle_route_preflight(
    query: str,
    context: dict | None,
    *,
    coord_start: dict | None,
    coord_end: dict | None,
    coord_waypoints: list | None,
    travel_mode: str | None,
    uid: str | None,
    dependencies: PlannerRoutePreflightDependencies,
) -> dict | None:
    """Run fixed map, follow-up, edit and ordered-stop flows in priority order."""
    if dependencies.ordered_spatial_reference_unverified(query):
        question = "后续地点与参照地点的空间关系暂无法核实，无法确认完整行程；请提供具体地点。"
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": question, "options": []},
            "needs_input": True,
            "place_request": None,
            "suggestions": None,
            "turns": 0,
        }

    map_response = map_coordinate_route.handle(
        map_coordinate_route.MapCoordinateRouteRequest(
            query=query,
            coord_start=coord_start,
            coord_end=coord_end,
            coord_waypoints=coord_waypoints,
            travel_mode=travel_mode,
            uid=uid,
        ),
        map_coordinate_route.MapCoordinateRouteHooks(
            max_via_points=dependencies.max_via_points,
            route_weather=dependencies.route_weather,
            execute_tool=dependencies.execute_tool,
            normalize_timings=dependencies.normalize_timings,
            build_route_message=dependencies.build_route_message,
            road_condition_feedback=dependencies.road_condition_feedback,
            route_verification_failure_response=dependencies.route_verification_failure_response,
            add_route_weather=dependencies.add_route_weather,
        ),
    )
    if map_response is not None:
        return map_response

    from agents.context_builder import is_route_followup, named_destination_followup
    from agents.parser import detect_travel_mode

    active_request = ((context or {}).get("active_task_request")
                      if isinstance(context, dict) else None)
    followup_response = place_route_followup_flow.handle(
        place_route_followup_flow.PlaceRouteFollowupRequest(
            query=query,
            active_request=active_request,
            place_request=(context or {}).get("place_request"),
            previous_route_state=(context or {}).get("previous_route_state"),
            coord_start=coord_start,
            travel_mode=travel_mode,
            uid=uid,
        ),
        place_route_followup_flow.PlaceRouteFollowupHooks(
            named_destination_followup=dependencies.named_destination_followup,
            explicit_start_name=dependencies.explicit_start_name,
            recommendation_near_reference_from_text=(
                dependencies.recommendation_near_reference_from_text
            ),
            ordered_via_request=dependencies.ordered_via_request,
            named_via_request=dependencies.named_via_request,
            find_poi_ambiguous=dependencies.find_poi_ambiguous,
            detect_travel_mode=detect_travel_mode,
            place_request_state=dependencies.place_request_state,
            execute_tool=dependencies.execute_tool,
            normalize_timings=dependencies.normalize_timings,
            build_route_message=dependencies.build_route_message,
            road_condition_feedback=dependencies.road_condition_feedback,
            detect_strategy_hint=dependencies.detect_strategy_hint,
        ),
    )
    if followup_response is not None:
        return followup_response

    route_edit_response = place_route_edit_flow.handle(
        place_route_edit_flow.PlaceRouteEditRequest(
            query=query,
            prior_route=(context or {}).get("previous_route_state"),
            place_request=(context or {}).get("place_request"),
            uid=uid,
        ),
        place_route_edit_flow.PlaceRouteEditHooks(
            is_route_followup=is_route_followup,
            named_destination_followup=named_destination_followup,
            detect_travel_mode=detect_travel_mode,
            explicit_route_edit=dependencies.explicit_route_edit,
            replan_tool_request=dependencies.replan_tool_request,
            route_weather=dependencies.route_weather,
            execute_tool=dependencies.execute_tool,
            normalize_timings=dependencies.normalize_timings,
            build_route_message=dependencies.build_route_message,
            road_condition_feedback=dependencies.road_condition_feedback,
            route_verification_failure_response=dependencies.route_verification_failure_response,
            add_route_weather=dependencies.add_route_weather,
        ),
    )
    if route_edit_response is not None:
        return route_edit_response

    original_request = ((context or {}).get("active_task_request") or query)
    named_via = (
        dependencies.ordered_via_request(original_request)
        or dependencies.named_via_request(original_request)
    )
    via_response = place_route_named_via_flow.handle(
        place_route_named_via_flow.PlaceRouteNamedViaRequest(
            query=query,
            original_request=original_request,
            named_via=named_via,
            coord_start=coord_start,
            travel_mode=travel_mode,
            uid=uid,
        ),
        place_route_named_via_flow.PlaceRouteNamedViaHooks(
            explicit_start_name=dependencies.explicit_start_name,
            continuation_start=dependencies.continuation_start,
            detect_travel_mode=detect_travel_mode,
            route_weather=dependencies.route_weather,
            execute_tool=dependencies.execute_tool,
            normalize_timings=dependencies.normalize_timings,
            build_route_message=dependencies.build_route_message,
            road_condition_feedback=dependencies.road_condition_feedback,
            route_verification_failure_response=dependencies.route_verification_failure_response,
            add_route_weather=dependencies.add_route_weather,
        ),
    )
    return via_response
