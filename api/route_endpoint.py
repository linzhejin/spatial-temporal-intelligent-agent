"""Resolve and snap one route endpoint against a mode-filtered graph."""

import math
from collections.abc import Callable
from typing import Any


def resolve_route_endpoint(
    endpoint: dict[str, Any],
    label: str,
    graph: Any,
    travel_mode: str,
    *,
    get_poi: Callable[[str], dict[str, Any] | None],
    navigation_wgs: Callable[[dict[str, Any], str], tuple[float, float]],
    get_nearest_node: Callable[[Any, float, float], Any],
    record_access: Callable[[str, str, Any, float, float], Any],
    make_error: Callable[[str, str, int], Any],
):
    """Return node, display name, resolved POI, or the existing API error response."""
    coordinates = endpoint.get("coordinates")
    is_coordinate = endpoint.get("type") == "coord" or (
        coordinates and coordinates.get("lng") is not None
    )
    if is_coordinate:
        if not coordinates:
            coordinates = endpoint
        try:
            lng = float(coordinates.get("lng", endpoint.get("lng")))
            lat = float(coordinates.get("lat", endpoint.get("lat")))
        except (TypeError, ValueError):
            return None, None, None, make_error(
                "invalid_coordinates", f"{label}坐标无效", 400,
            )
        if not (
            math.isfinite(lng)
            and math.isfinite(lat)
            and -180 <= lng <= 180
            and -90 <= lat <= 90
        ):
            return None, None, None, make_error(
                "invalid_coordinates", f"{label}坐标超出有效范围", 400,
            )
        try:
            node = get_nearest_node(graph, lng, lat)
        except RuntimeError as error:
            return None, None, None, make_error(
                "nearest_node_failed", f"{label}最近节点查找失败: {error}", 500,
            )
        display_name = endpoint.get("name") or label
        access_error = record_access(label, display_name, node, lng, lat)
        if access_error:
            return None, None, None, access_error
        return node, display_name, None, None

    name = endpoint.get("name")
    if not name:
        return None, None, None, make_error(
            "missing_poi_names", "端点需提供 name 或 coordinates", 400,
        )
    poi = get_poi(name)
    if poi is None:
        return None, None, None, make_error(
            "poi_not_found", f"{label} '{name}' 未找到", 404,
        )
    lng_wgs, lat_wgs = navigation_wgs(poi, travel_mode)
    try:
        node = get_nearest_node(graph, lng_wgs, lat_wgs)
    except RuntimeError as error:
        return None, None, None, make_error(
            "nearest_node_failed", f"{label}最近节点查找失败: {error}", 500,
        )
    access_error = record_access(label, poi["name"], node, lng_wgs, lat_wgs)
    if access_error:
        return None, None, None, access_error
    return node, poi["name"], poi, None
