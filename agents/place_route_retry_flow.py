"""Retry a saved compound route after its road data has changed."""

from collections.abc import Callable
from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class PlaceRouteRetryRequest:
    query: str
    place_request: dict | None
    uid: str | None = None


@dataclass(frozen=True)
class PlaceRouteRetryHooks:
    tools: Any
    replan_changed: Callable[..., tuple]
    build_route_message: Callable[[dict], str]
    place_replan_notice: Callable[[str | None], str]
    with_next_place_stage: Callable[..., dict]


def handle(request: PlaceRouteRetryRequest, hooks: PlaceRouteRetryHooks) -> dict | None:
    """Replan completed legs and resume later destinations when possible."""
    place_request = request.place_request
    if (not isinstance(place_request, dict)
            or place_request.get("pending_slot") != "route_retry"
            or not _is_retry_command(request.query)):
        return None

    old_legs = place_request.get("completed_legs") or []
    route, error = hooks.replan_changed(old_legs, {
        "query": place_request.get("original_query") or request.query,
        "uid": request.uid,
        "task_constraints": place_request.get("constraints") or {},
        "confirmed_strategy_override": place_request.get("confirmed_strategy_override"),
        "task_root_query": place_request.get("root_query") or "",
        "follow_up_requests": place_request.get("follow_up_requests") or [],
    })
    if not route:
        message = error or "当前无法可靠重算完整行程，请稍后重试。"
        return _clarification(message, place_request)

    end = (route.get("route_state") or {}).get("end") or {}
    destination = next(
        (poi for poi in hooks.tools.load_pois() if poi.get("id") == end.get("poi_id")),
        None,
    )
    followups = list(place_request.get("follow_up_requests") or [])
    if followups and not destination:
        return _clarification(
            "已重算的终点无法与后续目标可靠关联，请重新选择地点。",
            place_request,
        )

    response = {
        "response_kind": "route",
        "message": hooks.build_route_message(route) + hooks.place_replan_notice(None),
        "route": route,
        "route_kind": "via",
        "candidates": None,
        "clarify": None,
        "place_request": None,
        "needs_input": False,
        "suggestions": None,
        "turns": 0,
    }
    if not followups:
        return response

    resumed = {**place_request, "completed_legs": [], "pending_slot": None}
    return hooks.with_next_place_stage(response, destination, resumed, followups)


def _is_retry_command(query: str) -> bool:
    return bool(re.fullmatch(r"\s*(?:重试|重新规划|重新计算|重算)\s*[。！!]?\s*", query or ""))


def _clarification(message: str, place_request: dict) -> dict:
    return {
        "response_kind": "clarify",
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "needs_input": True,
        "place_request": place_request,
        "clarify": {"question": message, "options": ["重试"]},
        "suggestions": None,
        "turns": 0,
    }
