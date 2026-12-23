"""Validate and publish a road condition against the current road network."""
from __future__ import annotations

import hmac
import math
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RoadConditionPublishDependencies:
    condition_actions: Collection[str]
    travel_mode_keys: Collection[str]
    snap_max_dist_m: float
    ensure_network: Callable[[], tuple[Any, Any]]
    parse_edge_ref: Callable[[Any], tuple[int, int, int]]
    parse_time_input: Callable[[Any], float | None]
    snap_to_edge: Callable[..., dict | None]
    road_binding_token: Callable[[Any, dict, str], str]
    directional_corridor_edges: Callable[[Any, dict, str], Any]
    binding_error_type: type[Exception]
    add_condition: Callable[..., dict]
    already_published_error_type: type[Exception]
    condition_labels: Mapping[str, str]
    now: Callable[[], float]


@dataclass(frozen=True)
class RoadConditionPublishRejected:
    code: str
    message: str
    status: int


@dataclass(frozen=True)
class RoadConditionNetworkUnavailable:
    response: object


@dataclass(frozen=True)
class RoadConditionPublishResult:
    condition: dict
    snap: dict
    already_published: bool = False


RoadConditionPublishOutcome = (
    RoadConditionPublishRejected
    | RoadConditionNetworkUnavailable
    | RoadConditionPublishResult
)


def _rejected(code: str, message: str, status: int) -> RoadConditionPublishRejected:
    return RoadConditionPublishRejected(code, message, status)


def publish_road_condition(
    body: dict,
    *,
    identity: str,
    cond_type: str,
    name: str,
    source: dict | None,
    source_job_id: str | None,
    assisted_flood_source: bool,
    dependencies: RoadConditionPublishDependencies,
) -> RoadConditionPublishOutcome:
    """Apply request-level constraints, verify the selected road, then store it."""
    action = body.get("action")
    affected_modes = body.get("affected_modes")
    cost_multiplier = body.get("cost_multiplier")
    blocked_modes = body.get("blocked_modes")
    direction = body.get("direction", "both")

    if source_job_id and (
        action not in dependencies.condition_actions
        or not isinstance(affected_modes, list)
        or not affected_modes
        or len(affected_modes) > len(dependencies.travel_mode_keys)
        or any(not isinstance(mode, str) or mode not in dependencies.travel_mode_keys
               for mode in affected_modes)
        or len(set(affected_modes)) != len(affected_modes)
    ):
        return _rejected(
            "vision_effect_required",
            "发布影像路况时必须明确选择提示、缓行或封路，并指定受影响的出行方式。",
            400,
        )

    if action is None:
        if "blocked_modes" not in body:
            return _rejected(
                "route_effect_required",
                "请明确选择路线影响及受影响的出行方式；不能默认封闭所有方式。",
                400,
            )
        if (
            not isinstance(blocked_modes, list)
            or not blocked_modes
            or len(blocked_modes) > len(dependencies.travel_mode_keys)
            or any(not isinstance(mode, str) or mode not in dependencies.travel_mode_keys
                   for mode in blocked_modes)
            or len(set(blocked_modes)) != len(blocked_modes)
        ):
            return _rejected(
                "invalid_modes", "请至少选择一种有效且不重复的禁行方式。", 400,
            )
    elif (
        not isinstance(affected_modes, list)
        or not affected_modes
        or len(affected_modes) > len(dependencies.travel_mode_keys)
        or any(not isinstance(mode, str) or mode not in dependencies.travel_mode_keys
               for mode in affected_modes)
        or len(set(affected_modes)) != len(affected_modes)
    ):
        return _rejected(
            "invalid_modes", "请至少选择一种有效且不重复的受影响出行方式。", 400,
        )

    lng, lat = body.get("lng"), body.get("lat")
    lng_f, lat_f = float(lng), float(lat)
    if (
        not math.isfinite(lng_f)
        or not math.isfinite(lat_f)
        or not -180 <= lng_f <= 180
        or not -90 <= lat_f <= 90
    ):
        return _rejected("invalid_lnglat", "经纬度无效。", 400)

    edge_ref = None
    if "edge_ref" in body:
        try:
            edge_ref = dependencies.parse_edge_ref(body["edge_ref"])
        except ValueError:
            return _rejected("invalid_edge_ref", "道路标识无效，请重新选择。", 400)
    if assisted_flood_source and edge_ref is None:
        return _rejected(
            "flood_assistance_edge_required",
            "请先在地图上确认实际受影响的道路边。",
            409,
        )

    start_ts = dependencies.parse_time_input(body.get("start_time"))
    end_ts = dependencies.parse_time_input(body.get("end_time"))
    if start_ts and end_ts and end_ts <= start_ts:
        return _rejected("invalid_time", "结束时间必须晚于开始时间", 400)
    if source_job_id and (end_ts is None or end_ts <= dependencies.now()):
        return _rejected(
            "vision_event_expiry_required",
            "影像来源事件必须设置一个未来的结束时间。",
            400,
        )

    graph, network_error = dependencies.ensure_network()
    if network_error:
        return RoadConditionNetworkUnavailable(network_error)
    if edge_ref is not None and not graph.has_edge(*edge_ref):
        return _rejected("road_binding_changed", "道路已变化，请重新选择。", 409)

    snap = (
        dependencies.snap_to_edge(graph, lng_f, lat_f, edge_ref=edge_ref)
        if edge_ref is not None
        else dependencies.snap_to_edge(graph, lng_f, lat_f)
    )
    if snap is None:
        return _rejected(
            "too_far_from_road",
            f"点击位置离最近道路超过 {int(dependencies.snap_max_dist_m)} 米，请放大地图点在道路上",
            400,
        )

    if direction != "both" or edge_ref is not None:
        supplied_token = body.get("binding_token")
        expected_token = dependencies.road_binding_token(graph, snap, direction)
        if (
            not isinstance(supplied_token, str)
            or not re.fullmatch(r"[0-9a-f]{64}", supplied_token)
            or not hmac.compare_digest(supplied_token, expected_token)
        ):
            return _rejected(
                "road_binding_changed", "道路绑定已变化，请重新选路段并核对方向。", 409,
            )
        if direction != "both":
            try:
                if not dependencies.directional_corridor_edges(graph, snap, direction):
                    return _rejected(
                        "direction_unavailable",
                        "所选方向没有可确认的路网路段，请重新核对。",
                        422,
                    )
            except dependencies.binding_error_type:
                return _rejected(
                    "direction_unverifiable", "无法可靠确认所选方向，请重新选路段。", 422,
                )
        if not hmac.compare_digest(
            supplied_token,
            dependencies.road_binding_token(graph, snap, direction),
        ):
            return _rejected(
                "road_binding_changed", "道路数据在核对期间发生变化，请重新选路段。", 409,
            )

    if source is not None:
        source["associated_edge"] = {
            "u": int(snap["u"]),
            "v": int(snap["v"]),
            "key": int(snap.get("key", 0)),
            "road_name": str(snap.get("road_name") or ""),
        }

    try:
        condition = dependencies.add_condition(
            cond_type=cond_type,
            name=name[:30],
            edge=snap,
            click_point={"lng": lng_f, "lat": lat_f},
            description=(body.get("description") or "").strip()[:200],
            start_time=start_ts,
            end_time=end_ts,
            created_by=identity if identity == "web" else "token",
            source=source,
            action=action,
            affected_modes=affected_modes,
            cost_multiplier=cost_multiplier,
            blocked_modes=blocked_modes,
            direction=direction,
        )
    except dependencies.already_published_error_type as error:
        return RoadConditionPublishResult(error.condition, snap, already_published=True)

    condition["type_label"] = dependencies.condition_labels.get(cond_type, cond_type)
    return RoadConditionPublishResult(condition, snap)
