"""Resolve and validate endpoints for the deterministic chat route fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class LegacyChatEndpointDependencies:
    find_poi_ambiguous: Callable[[str], tuple[dict[str, Any] | None, list[dict[str, Any]]]]
    generate_poi_guidance: Callable[..., str]
    mode_filtered_graph: Callable[[Any, str], tuple[Any, str, float]]
    endpoint_to_wgs: Callable[[dict[str, Any], dict[str, Any], str], tuple[float, float]]
    haversine: Callable[[float, float, float, float], float]
    get_nearest_node: Callable[[Any, float, float], Any]
    route_endpoint_access: Callable[..., tuple[dict[str, Any] | None, Any]]
    ok_response: Callable[[dict[str, Any]], Any]
    error_response: Callable[[str, str, int], Any]


@dataclass(frozen=True)
class LegacyChatEndpointResult:
    endpoints: dict[str, Any] | None
    response: Any = None


def resolve_legacy_chat_endpoints(
    start: dict[str, Any],
    end: dict[str, Any],
    query: str,
    graph: Any,
    travel_mode: str,
    *,
    dependencies: LegacyChatEndpointDependencies,
) -> LegacyChatEndpointResult:
    """Resolve the old chat fallback's endpoint identities and road access."""
    if start.get("type") == "coord" and start.get("coordinates"):
        start_poi, start_alternatives = {"name": start.get("name") or "我的位置"}, []
    else:
        start_poi, start_alternatives = dependencies.find_poi_ambiguous(start.get("name"))
        if start_poi is None:
            guidance = dependencies.generate_poi_guidance(
                query, start.get("name"), alternatives=start_alternatives,
            )
            return LegacyChatEndpointResult(None, dependencies.ok_response({
                "task_type": "unknown",
                "message": guidance,
                "start": start,
                "end": end,
                "ambiguity": "请指定起点",
                "example_queries": ["从牌坊出发"],
            }))

    if end.get("type") == "coord" and end.get("coordinates"):
        end_poi, end_alternatives = {"name": end.get("name") or "我的位置"}, []
    else:
        end_poi, end_alternatives = dependencies.find_poi_ambiguous(end.get("name"))
        if end_poi is None:
            guidance = dependencies.generate_poi_guidance(
                query, end.get("name"), alternatives=end_alternatives,
            )
            return LegacyChatEndpointResult(None, dependencies.ok_response({
                "task_type": "unknown",
                "message": guidance,
                "start": start,
                "end": end,
                "ambiguity": "请指定终点",
                "example_queries": ["到樱顶"],
            }))

    graph, _mode_status, _mode_penalty = dependencies.mode_filtered_graph(graph, travel_mode)
    start_lng, start_lat = dependencies.endpoint_to_wgs(start, start_poi, travel_mode)
    end_lng, end_lat = dependencies.endpoint_to_wgs(end, end_poi, travel_mode)
    coordinates = (start_lng, start_lat, end_lng, end_lat)
    if (not all(math.isfinite(value) for value in coordinates)
            or not (-180 <= start_lng <= 180 and -90 <= start_lat <= 90
                    and -180 <= end_lng <= 180 and -90 <= end_lat <= 90)):
        return LegacyChatEndpointResult(
            None,
            dependencies.error_response("invalid_coordinates", "起点或终点坐标无效", 400),
        )

    if start.get("type") == "coord" or end.get("type") == "coord":
        if dependencies.haversine(start_lat, start_lng, end_lat, end_lng) < 10.0:
            return LegacyChatEndpointResult(
                None,
                dependencies.error_response(
                    "same_poi", "起点和终点距离太近，换一个目的地试试", 400,
                ),
            )
    elif start_poi.get("name") == end_poi.get("name"):
        return LegacyChatEndpointResult(
            None,
            dependencies.error_response("same_poi", "起点和终点相同，请选择不同的地点", 400),
        )

    try:
        start_node = dependencies.get_nearest_node(graph, start_lng, start_lat)
    except RuntimeError as error:
        return LegacyChatEndpointResult(
            None,
            dependencies.error_response(
                "nearest_node_failed", f"起点最近节点查找失败: {error}", 500,
            ),
        )
    try:
        end_node = dependencies.get_nearest_node(graph, end_lng, end_lat)
    except RuntimeError as error:
        return LegacyChatEndpointResult(
            None,
            dependencies.error_response(
                "nearest_node_failed", f"终点最近节点查找失败: {error}", 500,
            ),
        )

    start_access, start_error = dependencies.route_endpoint_access(
        graph, start_node, start_lng, start_lat, "起点",
    )
    if start_error:
        return LegacyChatEndpointResult(None, start_error)
    start_access["name"] = start.get("name") or "起点"
    end_access, end_error = dependencies.route_endpoint_access(
        graph, end_node, end_lng, end_lat, "终点",
    )
    if end_error:
        return LegacyChatEndpointResult(None, end_error)
    end_access["name"] = end.get("name") or "终点"

    return LegacyChatEndpointResult({
        "end_poi": end_poi,
        "start_node": start_node,
        "end_node": end_node,
        "start_lon_wgs": start_lng,
        "start_lat_wgs": start_lat,
        "end_lon_wgs": end_lng,
        "end_lat_wgs": end_lat,
        "endpoint_access": {"start": start_access, "end": end_access},
    })
