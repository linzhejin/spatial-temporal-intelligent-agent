"""Validate a selected place and turn it into the next route leg."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PlaceSelectionRequest:
    query: str
    place_request: dict | None
    selected_poi_id: str | None
    travel_mode: str | None
    uid: str | None


@dataclass(frozen=True)
class PlaceSelectionHooks:
    tools: Any
    explicit_place_start: Callable[[str], dict | None]
    current_coordinate_start: Callable[[], dict | None]
    place_request_state: Callable[..., dict]
    tool_constraints: Callable[[dict], dict]
    explicit_strategy: Callable[[str], str | None]
    execute_tool: Callable[..., Any]
    normalize_timings: Callable[..., dict]
    build_route_message: Callable[[dict], str]
    road_condition_feedback: Callable[[dict, str], str]
    with_next_place_stage: Callable[..., dict]


def handle(request: PlaceSelectionRequest, hooks: PlaceSelectionHooks) -> dict | None:
    """Validate the selected candidate, plan its route and preserve follow-ups."""
    selected_poi_id = request.selected_poi_id
    if not selected_poi_id:
        return None

    query = request.query
    place_request = request.place_request
    if (place_request and place_request.get("candidate_poi_ids")
            and selected_poi_id not in place_request["candidate_poi_ids"]):
        return {
            "response_kind": "chat",
            "message": "这个候选不属于当前列表，请重新搜索后选择。",
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": None,
            "place_request": None,
            "suggestions": None,
            "turns": 0,
        }

    selected_poi = next(
        (poi for poi in hooks.tools.load_pois() if poi.get("id") == selected_poi_id),
        None,
    )
    is_online_candidate = isinstance(selected_poi_id, str) and selected_poi_id.startswith("amap:")
    if is_online_candidate:
        snapshot = next(
            (row for row in (place_request or {}).get("candidate_places") or []
             if isinstance(row, dict) and row.get("poi_id") == selected_poi_id),
            None,
        )
        refreshed = hooks.tools.amap_poi.lookup_by_id(selected_poi_id)
        selected_poi = (
            hooks.tools.amap_poi.choose_match(snapshot.get("name"), [refreshed], known=snapshot)
            if snapshot and refreshed else None
        )

    if not selected_poi:
        message = (
            "这个在线候选已无法按原名称和位置重新核验，请重新搜索后选择。"
            if is_online_candidate else "这个地点已不在当前主数据中，请重新搜索。"
        )
        pending = deepcopy(place_request) if isinstance(place_request, dict) else None
        if pending is not None:
            pending.update({
                "pending_slot": "follow_up",
                "candidate_poi_ids": [],
                "candidate_places": [],
                "candidate_pool": [],
                "selected_poi_id": None,
            })
        return {
            "response_kind": "clarify",
            "message": message,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": message, "options": ["重新搜索"]},
            "place_request": pending,
            "needs_input": True,
            "suggestions": None,
            "turns": 0,
        }

    start_ref = (
        (place_request or {}).get("start")
        if (place_request or {}).get("pending_slot") == "destination"
        else hooks.explicit_place_start(query)
        or (place_request or {}).get("start")
        or hooks.current_coordinate_start()
    )
    if isinstance(start_ref, dict) and start_ref.get("ambiguous_name"):
        choices = [
            f"{poi.get('name')}（{poi.get('campus') or '校内'}）"
            for poi in start_ref["alternatives"]
        ]
        pending = hooks.place_request_state(
            query,
            pending_slot="start",
            start=None,
            previous=place_request,
            candidate_poi_ids=(place_request or {}).get("candidate_poi_ids", []),
        )
        question = "这个起点有多个匹配地点，请选一个。"
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": question, "options": choices},
            "place_request": pending,
            "suggestions": None,
            "turns": 0,
        }
    if not start_ref:
        pending = hooks.place_request_state(
            query,
            pending_slot="start",
            start=None,
            previous=place_request,
            selected_poi_id=selected_poi_id,
            candidate_poi_ids=(place_request or {}).get("candidate_poi_ids", []),
        )
        question = "你从哪里出发？可以点地图起点，或告诉我所在地点。"
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {
                "question": question,
                "options": ["地图上选起点", "告诉我所在地点"],
            },
            "place_request": pending,
            "suggestions": None,
            "turns": 0,
        }

    route_args = {
        "start": start_ref,
        "end": {
            "type": "poi",
            "poi_id": selected_poi_id,
            "name": selected_poi.get("name", ""),
        },
        "mode": (place_request or {}).get("mode") or request.travel_mode or "walk",
    }
    saved_constraints = (place_request or {}).get("constraints") or {}
    try:
        route_constraints = hooks.tool_constraints(saved_constraints)
    except ValueError:
        question = "任务约束无法确认，请保留需求后重试。"
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": question, "options": []},
            "place_request": place_request,
            "needs_input": True,
            "suggestions": None,
            "turns": 0,
        }
    if route_constraints:
        route_args["constraints"] = route_constraints
    full_request = (
        str((place_request or {}).get("original_query") or "") + " " + str(query)
    )
    route_strategy = (place_request or {}).get("strategy") or hooks.explicit_strategy(full_request)
    if route_strategy:
        route_args["strategy"] = route_strategy
    result, artifact = hooks.execute_tool(
        "plan_route", route_args, {"query": full_request, "uid": request.uid},
    )
    route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
    if route:
        route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
        follow_up_requests = (place_request or {}).get("follow_up_requests") or []
        suggestions = []
        if follow_up_requests:
            next_request = follow_up_requests[0]
            follow_query = str(next_request.get("query") or "").strip()
            if follow_query:
                continuation = f"从{selected_poi.get('name', '当前地点')}出发找{follow_query}"
                current_mode = route_args["mode"]
                if current_mode in {"bike", "drive"}:
                    continuation += "，" + {"bike": "骑行", "drive": "驾车"}[current_mode]
                if saved_constraints.get("avoid_steps"):
                    continuation += "，不走台阶"
                if saved_constraints.get("avoid_slope"):
                    continuation += "，避开陡坡"
                suggestions.append({
                    "label": "下一步：找餐饮" if any(
                        value in (next_request.get("activities") or [])
                        for value in ("meal", "canteen_meal", "restaurant_meal", "fast_food")
                    ) else "继续下一步",
                    "query": continuation,
                })
        response = {
            "response_kind": "route",
            "message": hooks.build_route_message(route)
            + hooks.road_condition_feedback(route, full_request),
            "route": route,
            "route_kind": "direct",
            "candidates": None,
            "clarify": None,
            "place_request": None,
            "suggestions": suggestions,
            "turns": 0,
        }
        return hooks.with_next_place_stage(
            response, selected_poi, place_request, follow_up_requests,
        )

    message = (result or {}).get("message") or "这条路线暂时无法生成。"
    pending = hooks.place_request_state(
        query,
        pending_slot="selection",
        start=start_ref,
        previous=place_request,
        selected_poi_id=selected_poi_id,
        candidate_poi_ids=(place_request or {}).get("candidate_poi_ids") or [selected_poi_id],
    )
    return {
        "response_kind": "clarify",
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "clarify": {"question": message, "options": ["重试"]},
        "needs_input": True,
        "place_request": pending,
        "suggestions": None,
        "turns": 0,
    }
