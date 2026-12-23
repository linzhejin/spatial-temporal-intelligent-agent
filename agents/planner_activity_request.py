"""Interpret deterministic activity and ordered-place requests before the LLM loop."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agents import activity_recommendation_flow


@dataclass(frozen=True)
class PlannerActivityRequestHooks:
    tools: Any
    explicit_place_start: Callable[..., Any]
    current_coordinate_start: Callable[..., Any]
    place_request_state: Callable[..., Any]
    candidate_limit: Callable[..., Any]
    candidate_radius_m: Callable[..., Any]
    candidate_constraints: Callable[..., Any]
    candidate_snapshot_rows: Callable[..., Any]
    execute_tool: Callable[..., Any]
    build_route_message: Callable[..., Any]
    road_condition_feedback: Callable[..., Any]
    detect_strategy_hint: Callable[..., Any]
    normalize_timings: Callable[..., Any]
    route_weather: Callable[..., Any]
    add_route_weather: Callable[..., Any]
    with_next_place_stage: Callable[..., Any]
    is_ordered_activity_origin_answer: Callable[..., bool]
    is_supported_ordered_activity_request: Callable[..., bool]
    detect_travel_mode: Callable[..., Any]


@dataclass(frozen=True)
class PlannerActivityRequestResult:
    response: dict | None
    travel_mode: str | None


def prepare_activity_request(
    query: str,
    context: dict | None,
    *,
    original_request: str,
    recommendation_query: str,
    place_request: dict | None,
    activity_revision: Any,
    coord_start: dict | None,
    coord_end: dict | None,
    travel_mode: str | None,
    uid: str | None,
    hooks: PlannerActivityRequestHooks,
) -> PlannerActivityRequestResult:
    """Handle ordered-origin and activity clarification before recommendation or chat."""
    if place_request and place_request.get("pending_slot") == "follow_up":
        original_request = place_request.get("original_query") or original_request
        recommendation_query = original_request
    ordered_stages = hooks.tools.resolve_activity_sequence(original_request)
    active_ordered_task = bool(
        not place_request
        and (context or {}).get("active_task_request")
        and ordered_stages
        and all(stage["intent"].get("status") == "resolved" for stage in ordered_stages)
    )
    origin_attempt = (
        hooks.explicit_place_start(query)
        if active_ordered_task
        and re.match(r"^(?:我(?:现在)?在|(?:我)?从|由)", str(query or "").strip())
        else None
    )
    if (
        origin_attempt
        and not origin_attempt.get("ambiguous_name")
        and (
            not hooks.is_ordered_activity_origin_answer(query)
            or not hooks.is_supported_ordered_activity_request(original_request)
        )
    ):
        question = (
            "原始行程或这次补充含有暂不能可靠处理的条件或改动，尚未生成候选。"
            "请点击刷新后重新输入完整行程、起点和条件。"
        )
        return PlannerActivityRequestResult({
            "response_kind": "clarify", "message": question, "route": None,
            "route_kind": None, "candidates": None, "needs_input": True,
            "clarify": {"question": question, "options": []}, "place_request": None,
            "suggestions": None, "turns": 0,
        }, travel_mode)

    ordered_origin_answer = bool(
        active_ordered_task
        and origin_attempt
        and hooks.is_ordered_activity_origin_answer(query)
        and hooks.is_supported_ordered_activity_request(original_request)
    )
    if ordered_origin_answer:
        detected_mode, explicit_mode = hooks.detect_travel_mode(query)
        if not explicit_mode:
            detected_mode, explicit_mode = hooks.detect_travel_mode(original_request)
        if explicit_mode:
            travel_mode = detected_mode

    if not place_request and not coord_end and not ordered_origin_answer:
        start_ref = hooks.explicit_place_start(query)
        origin_clause = re.match(
            r"^(?:我(?:现在)?在|(?:我)?从|由)[^，,。；;]{1,40}?"
            r"(?:出发|附近|旁边|周边|周围|这边)[，,。；;]?",
            str(query or "").strip(),
        ) or re.match(
            r"^(?:我(?:现在)?在|(?:我)?从|由)[^，,。；;]{1,40}[，,。；;]",
            str(query or "").strip(),
        )
        tail = str(query or "")[origin_clause.end():] if origin_clause else ""
        wants_route = hooks.tools.query_requests_route(tail) or bool(re.search(
            r"平坦(?:的)?路|平坦优先|风景优先|景观优先|少爬坡|少走坡|不走台阶",
            tail,
        ))
        named_destination = re.search(
            r"(?:到|去|前往|终点(?:是|为|设为|[:：]))\s*[^，,。；;]+", tail,
        )
        if (
            origin_clause
            and start_ref
            and not start_ref.get("ambiguous_name")
            and wants_route
            and not named_destination
            and not hooks.tools.resolve_activity_query(query)
        ):
            detected_mode, explicit_mode = hooks.detect_travel_mode(query)
            constraints = {}
            if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", query):
                constraints["avoid_steps"] = True
            if re.search(r"避坡|少爬坡|不想爬坡|避开陡坡", query):
                constraints["avoid_slope"] = True
            pending = hooks.place_request_state(
                query,
                pending_slot="destination",
                start=start_ref,
                mode=detected_mode if explicit_mode else travel_mode or "walk",
                constraints=constraints,
            )
            question = "你想去哪个地点？目的地明确后，我会从你说的起点规划路线。"
            return PlannerActivityRequestResult({
                "response_kind": "clarify", "message": question,
                "route": None, "route_kind": None, "candidates": None,
                "clarify": {"question": question, "options": []},
                "place_request": pending, "suggestions": None, "turns": 0,
            }, travel_mode)

    activity_sequence = ordered_stages
    sequence_followups = [
        {
            "query": item["query"],
            "activities": list(item["intent"].get("activities") or []),
            "subcategories": list(item["intent"].get("subcategories") or []),
        }
        for item in activity_sequence[1:]
    ]
    ordered_parts = re.split(r"(?:然后|接着|随后|之后|最后|再去|再)", str(original_request or ""))
    named_final = None
    if len(ordered_parts) > 1:
        final_name = ordered_parts[-1].strip(" ，,。；;、 ")
        final_name = re.sub(r"^(?:到|去|前往)\s*", "", final_name)
        if final_name:
            resolved_final, final_alternatives = hooks.tools.find_poi_ambiguous(final_name)
            if resolved_final and not final_alternatives:
                named_final = resolved_final
                named_followup = {
                    "query": final_name, "destination_poi_id": resolved_final["id"],
                    "activities": [], "subcategories": [],
                }
                if (
                    sequence_followups
                    and activity_sequence[-1]["query"].strip(" ，,。；;、 ")
                    == ordered_parts[-1].strip(" ，,。；;、 ")
                ):
                    sequence_followups[-1] = named_followup
                elif activity_sequence or hooks.tools.resolve_activity_query(ordered_parts[0]):
                    sequence_followups.append(named_followup)

    activity_intent = (
        activity_sequence[0]["intent"]
        if activity_sequence
        else hooks.tools.resolve_activity_query(original_request)
    )
    if place_request and place_request.get("pending_slot") == "activity":
        answer_intent = hooks.tools.resolve_activity_query(query)
        if not answer_intent:
            original_activity = hooks.tools.resolve_activity_query(
                (place_request or {}).get("original_query") or original_request
            )
            options = (original_activity or {}).get("options") or [
                "篮球", "羽毛球", "乒乓球", "足球", "其他球类",
            ]
            question = (
                f"校园地点库暂未标出明确支持「{query.strip()}」的场地。"
                "可以补充具体场馆名，或选择一个已收录的项目。"
            )
            return PlannerActivityRequestResult({
                "response_kind": "clarify", "message": question,
                "route": None, "route_kind": None, "candidates": None,
                "clarify": {"question": question, "options": options},
                "place_request": hooks.place_request_state(
                    query, pending_slot="activity", previous=place_request,
                ),
                "suggestions": None, "turns": 0,
            }, travel_mode)
        if answer_intent.get("status") == "needs_clarification":
            return PlannerActivityRequestResult({
                "response_kind": "clarify", "message": answer_intent["question"],
                "route": None, "route_kind": None, "candidates": None,
                "clarify": {
                    "question": answer_intent["question"],
                    "options": answer_intent["options"],
                },
                "place_request": hooks.place_request_state(
                    query, pending_slot="activity", previous=place_request,
                ),
                "suggestions": None, "turns": 0,
            }, travel_mode)
        activity_intent = answer_intent
        recommendation_query = f"{original_request} {query}"
    elif (
        activity_intent
        and activity_intent.get("status") == "needs_clarification"
        and not (place_request and place_request.get("pending_slot") in {"start", "selection"})
    ):
        start_ref = hooks.explicit_place_start(original_request)
        if start_ref and start_ref.get("ambiguous_name"):
            start_ref = None
        start_ref = start_ref or hooks.current_coordinate_start()
        constraints = {
            "avoid_steps": bool(re.search(
                r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", original_request,
            )),
            "avoid_slope": bool(re.search(
                r"避坡|少爬坡|不想爬坡|避开陡坡", original_request,
            )),
        }
        pending = hooks.place_request_state(
            original_request,
            activities=[],
            subcategories=[],
            pending_slot="activity",
            start=start_ref,
            constraints=constraints,
            follow_up_requests=sequence_followups,
            mode=travel_mode if travel_mode in {"walk", "bike", "drive"} else "walk",
        )
        if activity_intent.get("unresolved_requirements"):
            pending["unresolved_route_requirements"] = str(original_request or "")[:2000]
        return PlannerActivityRequestResult({
            "response_kind": "clarify", "message": activity_intent["question"],
            "route": None, "route_kind": None, "candidates": None,
            "clarify": {
                "question": activity_intent["question"],
                "options": activity_intent["options"],
            },
            "place_request": pending, "suggestions": None, "turns": 0,
        }, travel_mode)

    if place_request and place_request.get("pending_slot") == "activity":
        recommendation_query = f"{original_request} {query}"
    recommendation_categories = list(
        (activity_intent or {}).get("subcategories")
        or (place_request or {}).get("subcategories")
        or hooks.tools.infer_recommendation_subcategories(recommendation_query)
        or []
    )
    recommendation_activities = list(
        (activity_intent or {}).get("activities")
        or (place_request or {}).get("activities")
        or []
    )
    follow_up_requests = (place_request or {}).get("follow_up_requests") or sequence_followups
    recommendation_is_catalog = hooks.tools.is_poi_catalog_query(recommendation_query)
    recommendation_has_target = (
        hooks.tools._query_has_explicit_poi_destination(recommendation_query)
        and named_final is None
        and not (
            hooks.tools.recommendation_near_reference_from_text(recommendation_query)
            and not hooks.tools.query_requests_route(recommendation_query)
        )
    )
    route_to_nearest = bool(
        hooks.tools.query_requests_route(recommendation_query)
        and re.search(r"最近|离我最(?:近|方便)|距离最短", recommendation_query)
    )
    response = activity_recommendation_flow.handle(
        activity_recommendation_flow.ActivityRecommendationRequest(
            query=query,
            original_request=original_request,
            recommendation_query=recommendation_query,
            recommendation_categories=recommendation_categories,
            recommendation_activities=recommendation_activities,
            recommendation_has_target=recommendation_has_target,
            recommendation_is_catalog=recommendation_is_catalog,
            route_to_nearest=route_to_nearest,
            follow_up_requests=follow_up_requests,
            activity_sequence=activity_sequence,
            named_final=named_final,
            ordered_origin_answer=ordered_origin_answer,
            activity_revision=activity_revision,
            place_request=place_request,
            coord_start=coord_start,
            travel_mode=travel_mode,
            uid=uid,
        ),
        activity_recommendation_flow.ActivityRecommendationHooks(
            tools=hooks.tools,
            execute_tool=hooks.execute_tool,
            explicit_place_start=hooks.explicit_place_start,
            place_request_state=hooks.place_request_state,
            candidate_limit=hooks.candidate_limit,
            candidate_radius_m=hooks.candidate_radius_m,
            candidate_constraints=hooks.candidate_constraints,
            candidate_snapshot_rows=hooks.candidate_snapshot_rows,
            build_route_message=hooks.build_route_message,
            road_condition_feedback=hooks.road_condition_feedback,
            detect_strategy_hint=hooks.detect_strategy_hint,
            normalize_timings=hooks.normalize_timings,
            route_weather=hooks.route_weather,
            add_route_weather=hooks.add_route_weather,
            with_next_place_stage=hooks.with_next_place_stage,
        ),
    )
    return PlannerActivityRequestResult(response, travel_mode)
