"""Parse and validate a road-condition snap-preview query."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping


@dataclass(frozen=True)
class RoadConditionSnapRequest:
    condition_type: str
    direction: str
    action: str | None
    affected_modes: list[str]
    cost_multiplier: float
    longitude: float
    latitude: float
    edge_ref: tuple[int, int, int] | None


@dataclass(frozen=True)
class RoadConditionSnapRequestError:
    code: str
    message: str
    status: int = 400


@dataclass(frozen=True)
class RoadConditionSnapRequestDependencies:
    condition_effects: Mapping[str, Any]
    condition_directions: Collection[str]
    condition_actions: Collection[str]
    travel_modes: Collection[str]
    parse_edge_ref: Callable[[Any], tuple[int, int, int]]


def prepare_road_condition_snap_request(
    query,
    *,
    dependencies: RoadConditionSnapRequestDependencies,
) -> RoadConditionSnapRequest | RoadConditionSnapRequestError:
    """Validate preview query fields without loading or querying the road graph."""
    condition_type = (query.get("type") or "").strip()
    if condition_type and condition_type not in dependencies.condition_effects:
        return RoadConditionSnapRequestError("invalid_type", f"未知路况类型: {condition_type}")

    direction = query.get("direction", "both")
    if direction not in dependencies.condition_directions:
        return RoadConditionSnapRequestError("invalid_direction", "请选择有效的道路影响方向。")

    action = (query.get("action") or "").strip() or None
    affected_modes = [item for item in query.get("modes", "").split(",") if item]
    try:
        cost_multiplier = float(query.get("cost_multiplier", "1.5"))
    except (TypeError, ValueError):
        return RoadConditionSnapRequestError(
            "invalid_cost_multiplier", "缓行成本倍数必须是数字",
        )

    if action is not None:
        if action not in dependencies.condition_actions:
            return RoadConditionSnapRequestError(
                "invalid_action", "路况影响动作只能是提示、缓行或禁止通行。",
            )
        if (not affected_modes or len(affected_modes) != len(set(affected_modes))
                or any(mode not in dependencies.travel_modes for mode in affected_modes)):
            return RoadConditionSnapRequestError(
                "invalid_modes", "请选择有效且不重复的受影响出行方式。",
            )
        if action == "slowdown" and not 1 <= cost_multiplier <= 5:
            return RoadConditionSnapRequestError(
                "invalid_cost_multiplier", "缓行成本倍数必须在 1 到 5 之间",
            )

    try:
        longitude = float(query.get("lng"))
        latitude = float(query.get("lat"))
    except (TypeError, ValueError):
        return RoadConditionSnapRequestError("invalid_lnglat", "lng/lat 必须是数字")
    if (not math.isfinite(longitude) or not math.isfinite(latitude)
            or not -180 <= longitude <= 180 or not -90 <= latitude <= 90):
        return RoadConditionSnapRequestError("invalid_lnglat", "经纬度无效。")

    edge_ref = None
    if any(name in query for name in ("u", "v", "key")):
        try:
            edge_ref = dependencies.parse_edge_ref({
                name: int(query[name]) for name in ("u", "v", "key")
            })
        except (KeyError, TypeError, ValueError):
            return RoadConditionSnapRequestError(
                "invalid_edge_ref", "道路标识无效，请重新选择。",
            )

    return RoadConditionSnapRequest(
        condition_type=condition_type,
        direction=direction,
        action=action,
        affected_modes=affected_modes,
        cost_multiplier=cost_multiplier,
        longitude=longitude,
        latitude=latitude,
        edge_ref=edge_ref,
    )
