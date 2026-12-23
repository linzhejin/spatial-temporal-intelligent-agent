"""Execute an explicitly ordered route with named intermediate stops."""

from collections.abc import Callable
from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class PlaceRouteNamedViaRequest:
    query: str
    original_request: str
    named_via: dict | None
    coord_start: dict | None
    travel_mode: str | None
    uid: str | None


@dataclass(frozen=True)
class PlaceRouteNamedViaHooks:
    explicit_start_name: Callable[[str], str | None]
    continuation_start: Callable[[str], str | None]
    detect_travel_mode: Callable[[str], tuple]
    route_weather: Callable[[str], Any]
    execute_tool: Callable[..., tuple]
    normalize_timings: Callable[..., dict]
    build_route_message: Callable[[dict], str]
    road_condition_feedback: Callable[[dict, str], str]
    route_verification_failure_response: Callable[..., dict]
    add_route_weather: Callable[[dict, Any], dict]


def handle(
    request: PlaceRouteNamedViaRequest,
    hooks: PlaceRouteNamedViaHooks,
) -> dict | None:
    """Plan the requested ordered stops without letting the model omit one."""
    named_via = request.named_via
    if not named_via:
        return None

    query = request.query or ""
    original_request = request.original_request or query
    via_names = named_via["via"] if isinstance(named_via["via"], list) else [named_via["via"]]
    revised_start = (
        (hooks.explicit_start_name(query) or hooks.continuation_start(query))
        if original_request != query else ""
    )
    start_name = revised_start or named_via["start"]
    if start_name in {"我这", "我这里", "我的位置", "当前位置"}:
        start_name = ""
    if not start_name and not request.coord_start:
        question = f"从哪里出发？我会经过{'、'.join(via_names)}，再到{named_via['end']}。"
        return {
            "response_kind": "clarify",
            "message": question,
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": {"question": question, "options": []},
            "suggestions": None,
            "turns": 0,
        }

    coord_start = request.coord_start
    start_ref = (
        {"name": coord_start.get("name") or "我的位置", "type": "coord",
         "lng": coord_start["lng"], "lat": coord_start["lat"]}
        if not start_name and coord_start else {"name": start_name, "type": "poi"}
    )
    full_request = str(original_request) + " " + str(query)
    constraints = {}
    if "避坡" in full_request or "陡坡" in full_request:
        constraints["slope"] = "avoid"
    if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", full_request):
        constraints["avoid_steps"] = True
    if re.search(
        r"不(?:用|需要)(?:再)?避(?:开)?(?:陡坡|坡)|可以(?:爬|走)(?:坡|陡坡)", query,
    ):
        constraints.pop("slope", None)
    if re.search(
        r"(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)|不(?:用|需要)避开(?:楼梯|台阶)", query,
    ):
        constraints.pop("avoid_steps", None)

    mode = request.travel_mode if request.travel_mode in {"walk", "bike", "drive"} else "walk"
    for text in (original_request, query):
        detected_mode, explicit_mode = hooks.detect_travel_mode(text)
        if explicit_mode:
            mode = detected_mode
    args = {
        "start": start_ref,
        "end": {"name": named_via["end"], "type": "poi"},
        "via_points": [{"name": name, "type": "poi"} for name in via_names],
        "mode": mode,
    }
    if constraints:
        args["constraints"] = constraints

    weather = hooks.route_weather(full_request)
    result, artifact = hooks.execute_tool(
        "plan_via_route", args, {"query": full_request, "uid": request.uid},
    )
    route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
    if route:
        route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
        return hooks.add_route_weather({
            "response_kind": "route",
            "message": hooks.build_route_message(route)
            + hooks.road_condition_feedback(route, full_request),
            "route": route,
            "route_kind": "via",
            "candidates": None,
            "clarify": None,
            "suggestions": None,
            "turns": 0,
        }, weather)
    if isinstance(result, dict) and result.get("error") in {
        "route_verification_failed", "route_verification_unknown",
    }:
        return hooks.add_route_weather(hooks.route_verification_failure_response(
            result,
            message="按你指定的途经顺序规划的路线未通过独立核验，没有显示路线。",
        ), weather)

    question = (result or {}).get("message") or "途经点或终点暂时无法确认，请换个地点名称。"
    return hooks.add_route_weather({
        "response_kind": "clarify",
        "message": question,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "clarify": {"question": question, "options": []},
        "suggestions": None,
        "turns": 0,
    }, weather)
