"""直接执行地图上明确选择的多途经点路线。"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MapCoordinateRouteRequest:
    query: str
    coord_start: object
    coord_end: object
    coord_waypoints: object
    travel_mode: str | None
    uid: str | None


@dataclass(frozen=True)
class MapCoordinateRouteHooks:
    max_via_points: int
    route_weather: Callable[[str], object]
    execute_tool: Callable[[str, dict, dict], tuple]
    normalize_timings: Callable[[object], dict]
    build_route_message: Callable[[dict], str]
    road_condition_feedback: Callable[[dict, str], str]
    route_verification_failure_response: Callable[..., dict]
    add_route_weather: Callable[[dict, object], dict]


def handle(request: MapCoordinateRouteRequest, hooks: MapCoordinateRouteHooks) -> dict | None:
    """地图点齐全时直接规划，未满足条件时交给后续处理。"""
    if not (
        "地图标记" in (request.query or "")
        and isinstance(request.coord_start, dict)
        and isinstance(request.coord_end, dict)
        and isinstance(request.coord_waypoints, list)
        and request.coord_waypoints
        and len(request.coord_waypoints) <= hooks.max_via_points
    ):
        return None

    refs = [request.coord_start, *request.coord_waypoints, request.coord_end]
    if not all(
        isinstance(ref, dict) and ref.get("lng") is not None and ref.get("lat") is not None
        for ref in refs
    ):
        return None

    args = {
        "start": {
            "name": request.coord_start.get("name") or "地图起点",
            "type": "coord",
            "lng": request.coord_start["lng"],
            "lat": request.coord_start["lat"],
        },
        "end": {
            "name": request.coord_end.get("name") or "地图终点",
            "type": "coord",
            "lng": request.coord_end["lng"],
            "lat": request.coord_end["lat"],
        },
        "via_points": [
            {
                "name": point.get("name") or f"地图途经点{index}",
                "type": "coord",
                "lng": point["lng"],
                "lat": point["lat"],
            }
            for index, point in enumerate(request.coord_waypoints, start=1)
        ],
        "mode": request.travel_mode
        if request.travel_mode in {"walk", "bike", "drive"}
        else "walk",
    }
    weather = hooks.route_weather(request.query)
    result, artifact = hooks.execute_tool(
        "plan_via_route", args, {"query": request.query, "uid": request.uid}
    )
    route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
    if route:
        route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
        return hooks.add_route_weather(
            {
                "response_kind": "route",
                "message": hooks.build_route_message(route)
                + hooks.road_condition_feedback(route, request.query),
                "route": route,
                "route_kind": (artifact or {}).get("route_kind", "via"),
                "candidates": None,
                "clarify": None,
                "suggestions": None,
                "turns": 0,
            },
            weather,
        )
    if isinstance(result, dict) and result.get("error") in {
        "route_verification_failed",
        "route_verification_unknown",
    }:
        return hooks.add_route_weather(
            hooks.route_verification_failure_response(
                result,
                message="你选定的地图点路线未通过独立核验，没有显示路线。",
            ),
            weather,
        )
    return hooks.add_route_weather(
        {
            "response_kind": "chat",
            "message": (result or {}).get(
                "message", "多途经点路线暂时无法生成，请调整地点后重试。"
            ),
            "route": None,
            "route_kind": None,
            "candidates": None,
            "clarify": None,
            "suggestions": None,
            "turns": 0,
        },
        weather,
    )
