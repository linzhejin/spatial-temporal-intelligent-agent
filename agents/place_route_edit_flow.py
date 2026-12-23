"""Apply spoken edits to a previously validated route."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any
from uuid import uuid4

from agents.context_builder import named_destination_followup
from agents.route_state import apply_change, validate_route_state


@dataclass(frozen=True)
class PlaceRouteEditRequest:
    query: str
    prior_route: dict | None
    place_request: dict | None
    uid: str | None


@dataclass(frozen=True)
class PlaceRouteEditHooks:
    is_route_followup: Callable[[str], bool]
    named_destination_followup: Callable[[str], list[dict]]
    detect_travel_mode: Callable[[str], tuple]
    explicit_route_edit: Callable[[str, dict], dict | None]
    replan_tool_request: Callable[[dict], tuple]
    route_weather: Callable[[str], Any]
    execute_tool: Callable[..., tuple]
    normalize_timings: Callable[..., dict]
    build_route_message: Callable[[dict], str]
    road_condition_feedback: Callable[[dict, str], str]
    route_verification_failure_response: Callable[..., dict]
    add_route_weather: Callable[[dict, Any], dict]


def handle(request: PlaceRouteEditRequest, hooks: PlaceRouteEditHooks) -> dict | None:
    """Handle a route-mode or route-content edit without entering the LLM loop."""
    query = request.query or ""
    prior_route = request.prior_route
    if not isinstance(prior_route, dict) or not hooks.is_route_followup(query):
        return None

    mode_change = has_mode_change_phrase(query)
    endpoint_edits = list(re.finditer(
        r"(?:^|[，,；;])\s*(?:把|将)?(起点|终点)(?:改为|改成|换成|换为)\s*([^，,；;。]+)",
        query,
    ))
    unsupported_route_edit = re.search(
        r"(?:途经|途径|经过|台阶|楼梯|陡坡|策略|风景|平坦|最短).{0,8}"
        r"(?:改为|改成|换成|换为|新增|添加|删除|取消|去掉)", query,
    ) or re.search(
        r"(?:新增|添加|删除|取消|去掉|避开|不走|允许).{0,8}"
        r"(?:途经|途径|台阶|楼梯|陡坡)", query,
    )
    mentioned_endpoint_edits = list(re.finditer(
        r"(?:起点|终点).{0,3}(?:改为|改成|换成|换为)", query,
    ))
    can_apply_mode_edit = (
        mode_change
        and not isinstance(request.place_request, dict)
        and not unsupported_route_edit
        and len(mentioned_endpoint_edits) == len(endpoint_edits)
    )
    if can_apply_mode_edit:
        mode, explicit = hooks.detect_travel_mode(query)
        if explicit:
            requested = apply_change(prior_route, {"travel_mode": mode})
            for edit in endpoint_edits:
                field = "start" if edit.group(1) == "起点" else "end"
                requested[field] = {"name": edit.group(2).strip(), "type": "poi"}
            requested = validate_route_state(requested)
            tool_name, args = hooks.replan_tool_request(requested)
            return _execute_replan(
                query=query,
                tool_name=tool_name,
                args=args,
                route_kind=requested["route_kind"],
                tool_query=requested["original_query"],
                request=request,
                hooks=hooks,
                verification_message="切换出行方式后的路线未通过独立核验，没有显示路线。",
                fallback_message="这条路线暂时无法按新出行方式规划。",
            )

    destination_matches = hooks.named_destination_followup(query)
    if (len(destination_matches) > 1
            or (destination_matches and prior_route.get("route_kind")
                not in {"direct", "via", "itinerary"})):
        question = (
            "这个地点名称对应多个地点，请说明更完整的地点名称。"
            if len(destination_matches) > 1
            else "上一条是多段或游览路线，请明确说明要替换的终点或行程段。"
        )
        return _clarification(question)

    requested = hooks.explicit_route_edit(query, prior_route)
    if requested is None:
        return None

    tool_name, args = hooks.replan_tool_request(requested)
    lead = (
        f"按你的追问，沿用原起点，将终点改为{requested['end']['name']}。"
        if destination_matches else ""
    )
    return _execute_replan(
        query=query,
        tool_name=tool_name,
        args=args,
        route_kind=requested["route_kind"],
        tool_query=query,
        request=request,
        hooks=hooks,
        verification_message="修改后的路线未通过独立核验，没有显示路线。",
        fallback_message="这条路线暂时无法按新要求规划。",
        lead=lead,
    )


def explicit_route_edit(query: str, prior_route: dict) -> dict | None:
    """Apply one supported spoken edit while retaining untouched route fields."""
    text = (query or "").strip().rstrip("。")
    prefix = r"(?:把|将)?(?:刚才(?:的)?|这条|原)路线"
    strategy = re.fullmatch(
        prefix + r"(?:改为|改成|走)(平坦优先|风景优先|绿意优先|最短路径)"
        r"(?:[，,；;]\s*((?:别走|不走|避开)(?:已标记的)?(?:台阶|楼梯)(?:仍然|继续)保留))?",
        text,
    )
    if strategy:
        name = {"平坦优先": "flat", "风景优先": "scenery",
                "绿意优先": "greenery", "最短路径": "shortest"}[strategy.group(1)]
        changed = apply_change(prior_route, {"strategy": name})
        if strategy.group(2):
            changed["hard_constraints"]["avoid_steps"] = True
        changed["strategy"]["source"] = "explicit_nl"
        return changed

    endpoint = re.fullmatch(prefix + r"(起点|终点)改为([^，,。；;]+)", text)
    if endpoint:
        place = endpoint.group(2).strip()
        if not place or place in {"我这里", "我的位置", "当前位置"}:
            return None
        changed = deepcopy(validate_route_state(prior_route))
        changed["start" if endpoint.group(1) == "起点" else "end"] = {
            "name": place, "type": "poi"
        }
        changed["route_id"] = f"route-{uuid4().hex}"
        return validate_route_state(changed)

    alternatives = named_destination_followup(query)
    if len(alternatives) == 1 and prior_route.get("route_kind") in {"direct", "via", "itinerary"}:
        place = alternatives[0]
        changed = deepcopy(validate_route_state(prior_route))
        changed["end"] = {"name": place["name"], "type": "poi", "poi_id": place["id"]}
        changed["route_id"] = f"route-{uuid4().hex}"
        return validate_route_state(changed)

    constraint = re.fullmatch(
        prefix + r"(不走台阶|避开台阶|避开陡坡|不走楼梯|可以走台阶了)", text,
    )
    if constraint:
        changed = deepcopy(validate_route_state(prior_route))
        command = constraint.group(1)
        if command == "可以走台阶了":
            changed["hard_constraints"].pop("avoid_steps", None)
        elif command == "避开陡坡":
            changed["hard_constraints"]["slope"] = "avoid"
        else:
            changed["hard_constraints"]["avoid_steps"] = True
        changed["route_id"] = f"route-{uuid4().hex}"
        return validate_route_state(changed)
    return None


def has_mode_change_phrase(query: str) -> bool:
    return bool(re.search(
        r"(?:切换到?|改成|改为|换成|改走).{0,5}(?:步行|走路|骑行|骑车|开车|驾车)",
        query or "",
    ))


def _execute_replan(*, query: str, tool_name: str, args: dict, route_kind: str,
                    tool_query: str, request: PlaceRouteEditRequest,
                    hooks: PlaceRouteEditHooks, verification_message: str,
                    fallback_message: str,
                    lead: str = "") -> dict:
    weather = hooks.route_weather(query)
    result, artifact = hooks.execute_tool(
        tool_name, args, {"query": tool_query, "uid": request.uid, "replan": True},
    )
    route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
    if route:
        route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
        response = {
            "response_kind": "route",
            "message": lead + hooks.build_route_message(route)
            + hooks.road_condition_feedback(route, query),
            "route": route,
            "route_kind": route_kind,
            "candidates": None,
            "clarify": None,
            "suggestions": None,
            "turns": 0,
        }
        return hooks.add_route_weather(response, weather)
    if (isinstance(result, dict)
            and result.get("error") in {"route_verification_failed", "route_verification_unknown"}):
        response = hooks.route_verification_failure_response(
            result, message=verification_message,
        )
        return hooks.add_route_weather(response, weather)
    response = {
        "response_kind": "chat",
        "message": (result or {}).get("message") or fallback_message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "clarify": None,
        "suggestions": None,
        "turns": 0,
    }
    return hooks.add_route_weather(response, weather)


def _clarification(question: str) -> dict:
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
