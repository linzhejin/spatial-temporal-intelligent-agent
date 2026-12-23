"""Handle administrator corrections to an image road event's map binding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoadConditionRebindDependencies:
    list_conditions: Callable[..., list[dict]]
    ensure_network: Callable[[], tuple[Any, Any]]
    snap_to_edge: Callable[..., dict | None]
    snap_max_dist_m: float
    rebind_vision_condition_edge: Callable[..., dict | None]
    road_conditions_unavailable_error: type[Exception]
    condition_labels: dict[str, str]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]
    logger: Any


def rebind_road_condition(
    condition_id: str,
    body: dict,
    identity: str,
    *,
    dependencies: RoadConditionRebindDependencies,
):
    """Validate an isolated correction request and rebind a vision event."""
    if body.get("action") is not None or any(
        body.get(field) is not None
        for field in ("name", "description", "start_time", "end_time")
    ):
        return dependencies.error_response(
            "invalid_rebind_request", "道路更正请单独提交，不要同时修改事件其他字段。", 400,
        )

    point = body.get("road_point")
    if not isinstance(point, dict):
        return dependencies.error_response("invalid_road_point", "请在地图上重新选择道路。", 400)
    if isinstance(point.get("lng"), bool) or isinstance(point.get("lat"), bool):
        return dependencies.error_response("invalid_road_point", "道路位置坐标无效。", 400)
    try:
        lng, lat = float(point.get("lng")), float(point.get("lat"))
    except (TypeError, ValueError):
        return dependencies.error_response("invalid_road_point", "道路位置坐标无效。", 400)
    if not (
        math.isfinite(lng) and math.isfinite(lat)
        and 70 <= lng <= 140 and 0 <= lat <= 60
    ):
        return dependencies.error_response("invalid_road_point", "道路位置坐标无效。", 400)

    field_confirmation = str(body.get("field_confirmation") or "").strip()
    if not 8 <= len(field_confirmation) <= 300:
        return dependencies.error_response(
            "field_confirmation_required", "请填写道路更正依据（8 至 300 字）。", 400,
        )

    try:
        existing = next((
            item for item in dependencies.list_conditions(include_inactive=True, strict=True)
            if item.get("id") == condition_id
        ), None)
        if existing is None or existing.get("revoked_at"):
            return dependencies.error_response(
                "not_found", f"路况事件 {condition_id} 不存在", 404,
            )
        if (existing.get("source") or {}).get("kind") != "vision_job":
            return dependencies.error_response(
                "vision_event_required", "只有影像来源事件可以使用此项道路更正。", 409,
            )
        graph, error = dependencies.ensure_network()
        if error:
            return error
        snap = dependencies.snap_to_edge(graph, lng, lat)
        if snap is None or float(snap.get("dist_m", float("inf"))) > dependencies.snap_max_dist_m:
            return dependencies.error_response(
                "too_far_from_road",
                f"新位置离校园路网超过 {int(dependencies.snap_max_dist_m)} 米，请放大地图后点在正确道路上。",
                400,
            )
        updated = dependencies.rebind_vision_condition_edge(
            condition_id,
            snap,
            field_confirmation=field_confirmation,
            actor=identity,
        )
    except dependencies.road_conditions_unavailable_error:
        dependencies.logger.exception("读取路况事件失败，拒绝更正道路绑定")
        return dependencies.error_response(
            "road_conditions_unavailable", "路况数据暂时不可用，无法更正道路。", 503,
        )
    except ValueError as error:
        return dependencies.error_response("invalid_field", str(error), 400)

    if updated is None:
        return dependencies.error_response("not_found", f"路况事件 {condition_id} 不存在", 404)
    updated["type_label"] = dependencies.condition_labels.get(
        updated.get("type"), updated.get("type"),
    )
    return dependencies.success_response({"condition": updated, "snap": snap})
