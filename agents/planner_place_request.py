"""Coordinate pending place-request review and candidate selection stages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agents import place_candidate_refresh_flow
from agents import place_request_choice_flow
from agents import place_request_goal_review
from agents import place_route_edit_flow
from agents import place_route_retry_flow
from agents import place_selection_flow


@dataclass(frozen=True)
class PlannerPlaceRequestHooks:
    tools: Any
    apply_place_request_correction: Callable[..., Any]
    selected_candidate_from_text: Callable[..., Any]
    explicit_named_place_choice: Callable[..., Any]
    place_activity_revision: Callable[..., Any]
    exact_local_place_choices: Callable[..., Any]
    place_candidate_constraints: Callable[..., Any]
    place_candidate_radius_m: Callable[..., Any]
    place_candidate_limit: Callable[..., Any]
    candidate_snapshot_rows: Callable[..., Any]
    execute_tool: Callable[..., Any]
    place_request_state: Callable[..., Any]
    tool_constraints: Callable[..., Any]
    explicit_strategy: Callable[..., Any]
    normalize_timings: Callable[..., Any]
    build_route_message: Callable[..., Any]
    road_condition_feedback: Callable[..., Any]
    place_replan_notice: Callable[..., Any]
    replan_changed_place_route: Callable[..., Any]
    with_next_place_stage: Callable[..., Any]
    current_coordinate_start: Callable[..., Any]
    explicit_place_start: Callable[..., Any]


@dataclass(frozen=True)
class PlannerPlaceRequestResult:
    response: dict | None
    original_request: str
    place_request: dict | None
    activity_revision: Any
    recommendation_query: str


def prepare_place_request(
    query: str,
    context: dict | None,
    *,
    uid: str | None,
    coord_start: dict | None,
    travel_mode: str | None,
    hooks: PlannerPlaceRequestHooks,
) -> PlannerPlaceRequestResult:
    """Review, refresh, and resolve pending place-request state before planning."""
    original_request = (context or {}).get("active_task_request") or query
    place_request = context.get("place_request") if isinstance(context, dict) else None
    selected_for_goal_review = (
        context.get("selected_poi_id") if isinstance(context, dict) else None
    )
    goal_review = place_request_goal_review.review_pending_place_goal(
        query,
        place_request,
        selected_for_goal_review,
        place_request_goal_review.PlaceRequestGoalReviewHooks(
            apply_place_request_correction=hooks.apply_place_request_correction,
            selected_candidate_from_text=hooks.selected_candidate_from_text,
        ),
    )
    place_request = goal_review.place_request
    confirmed_goal = goal_review.confirmed_goal
    if goal_review.response is not None:
        return PlannerPlaceRequestResult(
            goal_review.response, original_request, place_request, None, original_request,
        )

    external_selection = context.get("selected_poi_id") if isinstance(context, dict) else None
    choice_result = place_request_choice_flow.resolve_place_request_choice(
        place_request_choice_flow.PlaceRequestChoiceRequest(
            query=query,
            place_request=place_request,
            external_selection=external_selection,
            context_is_dict=isinstance(context, dict),
            confirmed_goal=confirmed_goal,
        ),
        place_request_choice_flow.PlaceRequestChoiceHooks(
            explicit_named_place_choice=hooks.explicit_named_place_choice,
            place_activity_revision=hooks.place_activity_revision,
            selected_candidate_from_text=hooks.selected_candidate_from_text,
            exact_local_place_choices=hooks.exact_local_place_choices,
            apply_place_request_correction=hooks.apply_place_request_correction,
        ),
    )
    place_request = choice_result.place_request
    selected_poi_id = choice_result.selected_poi_id
    fresh_named_choice = choice_result.fresh_named_choice
    activity_revision = choice_result.activity_revision
    if choice_result.response is not None:
        return PlannerPlaceRequestResult(
            choice_result.response,
            original_request,
            place_request,
            activity_revision,
            original_request,
        )

    refresh_response = place_candidate_refresh_flow.refresh_stale_candidates(
        place_candidate_refresh_flow.PlaceCandidateRefreshRequest(
            query=query,
            uid=uid,
            place_request=place_request,
            selected_poi_id=selected_poi_id,
            fresh_named_choice=fresh_named_choice,
        ),
        place_candidate_refresh_flow.PlaceCandidateRefreshHooks(
            place_candidate_constraints=hooks.place_candidate_constraints,
            place_candidate_radius_m=hooks.place_candidate_radius_m,
            place_candidate_limit=hooks.place_candidate_limit,
            candidate_snapshot_rows=hooks.candidate_snapshot_rows,
            execute_tool=hooks.execute_tool,
        ),
    )
    if refresh_response is not None:
        return PlannerPlaceRequestResult(
            refresh_response,
            original_request,
            place_request,
            activity_revision,
            original_request,
        )

    retry_response = place_route_retry_flow.handle(
        place_route_retry_flow.PlaceRouteRetryRequest(
            query=query, place_request=place_request, uid=uid,
        ),
        place_route_retry_flow.PlaceRouteRetryHooks(
            tools=hooks.tools,
            replan_changed=hooks.replan_changed_place_route,
            build_route_message=hooks.build_route_message,
            place_replan_notice=hooks.place_replan_notice,
            with_next_place_stage=hooks.with_next_place_stage,
        ),
    )
    if retry_response is not None:
        return PlannerPlaceRequestResult(
            retry_response, original_request, place_request, activity_revision, original_request,
        )

    if place_request and place_request.get("pending_slot") == "destination" and not selected_poi_id:
        destination, alternatives = hooks.tools.find_poi_ambiguous(query.strip())
        if destination and not alternatives:
            selected_poi_id = destination.get("id")
        elif alternatives:
            candidates = [
                {
                    "poi_id": poi.get("id"),
                    "place_id": poi.get("id"),
                    "name": poi.get("name"),
                    "campus": poi.get("campus"),
                    "subcategory": poi.get("subcategory"),
                }
                for poi in alternatives[:5]
                if poi.get("id")
            ]
            pending = hooks.place_request_state(
                place_request.get("original_query") or query,
                pending_slot="selection",
                previous=place_request,
                candidate_poi_ids=[item["poi_id"] for item in candidates],
            )
            question = "找到了几个相近地点，请选择具体的终点。"
            response = {
                "response_kind": "candidates", "message": question,
                "route": None, "route_kind": None, "candidates": candidates,
                "clarify": None, "place_request": pending,
                "suggestions": None, "turns": 0,
            }
            return PlannerPlaceRequestResult(
                response, original_request, place_request, activity_revision, original_request,
            )
        if not selected_poi_id:
            question = (
                "已更新出行条件。你要回哪栋宿舍？请说具体楼栋名称。"
                if place_route_edit_flow.has_mode_change_phrase(query)
                or re.search(r"台阶|楼梯|避坡|陡坡", query)
                else "还没找到这个楼栋。请说宿舍的完整名称，例如“桂园6舍”。"
            )
            response = {
                "response_kind": "clarify", "message": question,
                "route": None, "route_kind": None, "candidates": None,
                "clarify": {"question": question, "options": []},
                "place_request": place_request, "suggestions": None, "turns": 0,
            }
            return PlannerPlaceRequestResult(
                response, original_request, place_request, activity_revision, original_request,
            )

    selection_response = place_selection_flow.handle(
        place_selection_flow.PlaceSelectionRequest(
            query=query,
            place_request=place_request,
            selected_poi_id=selected_poi_id,
            travel_mode=travel_mode,
            uid=uid,
        ),
        place_selection_flow.PlaceSelectionHooks(
            tools=hooks.tools,
            explicit_place_start=hooks.explicit_place_start,
            current_coordinate_start=hooks.current_coordinate_start,
            place_request_state=hooks.place_request_state,
            tool_constraints=hooks.tool_constraints,
            explicit_strategy=hooks.explicit_strategy,
            execute_tool=hooks.execute_tool,
            normalize_timings=hooks.normalize_timings,
            build_route_message=hooks.build_route_message,
            road_condition_feedback=hooks.road_condition_feedback,
            with_next_place_stage=hooks.with_next_place_stage,
        ),
    )
    if selection_response is not None:
        return PlannerPlaceRequestResult(
            selection_response, original_request, place_request, activity_revision, original_request,
        )

    return PlannerPlaceRequestResult(
        None,
        original_request,
        place_request,
        activity_revision,
        original_request,
    )
