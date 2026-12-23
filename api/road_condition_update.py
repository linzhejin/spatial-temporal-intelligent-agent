"""Apply reviewed edits and lifecycle changes to road-condition records."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class RoadConditionUpdateDependencies:
    parse_time_input: Callable[[Any], float | None]
    list_conditions: Callable[..., list[dict]]
    update_condition: Callable[..., dict | None]
    road_conditions_unavailable_error: type[Exception]
    condition_labels: Mapping[str, str]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]
    logger: Any


def update_road_condition_fields(
    condition_id: str,
    body: Any,
    identity: str,
    *,
    dependencies: RoadConditionUpdateDependencies,
) -> Any:
    """Validate editable fields, enforce source-expiry rules, and persist updates."""
    if not isinstance(body, dict):
        return dependencies.error_response("invalid_body", "请求体必须为 JSON 对象。", 400)

    changes = {}
    if body.get("action") == "end":
        changes["end_time"] = time.time()
    else:
        for field in ("name", "description"):
            if body.get(field) is not None:
                changes[field] = str(body[field])[:200]
        try:
            start_time = (
                dependencies.parse_time_input(body.get("start_time"))
                if body.get("start_time") is not None else None
            )
            end_time = None
            if "end_time" in body:
                end_time = dependencies.parse_time_input(body.get("end_time"))
                if end_time is None:
                    try:
                        current = next((item for item in dependencies.list_conditions(
                            include_inactive=True, strict=True,
                        ) if item.get("id") == condition_id), None)
                    except dependencies.road_conditions_unavailable_error:
                        dependencies.logger.exception("读取路况事件失败，拒绝修改结束时间")
                        return dependencies.error_response(
                            "road_conditions_unavailable",
                            "路况数据暂不可用，无法修改事件时间。",
                            503,
                        )
                    if current is None:
                        return dependencies.error_response(
                            "not_found", f"路况事件 {condition_id} 不存在", 404,
                        )
                    if (current.get("source") or {}).get("kind") == "vision_job":
                        return dependencies.error_response(
                            "vision_event_expiry_required",
                            "影像来源事件必须设置结束时间。",
                            400,
                        )
                    end_time = 0
        except ValueError as error:
            return dependencies.error_response("invalid_field", str(error), 400)

        if start_time is not None:
            changes["start_time"] = start_time
        if end_time is not None:
            changes["end_time"] = end_time

    if not changes:
        return dependencies.error_response("empty_changes", "没有可更新的字段", 400)

    try:
        updated = dependencies.update_condition(
            condition_id,
            changes,
            actor=identity,
            action="ended" if body.get("action") == "end" else "updated",
        )
    except dependencies.road_conditions_unavailable_error:
        dependencies.logger.exception("路况存储无效，拒绝更新")
        return dependencies.error_response(
            "road_conditions_unavailable",
            "现有路况数据无效，已拒绝修改；请先修复数据文件",
            503,
        )
    except ValueError as error:
        return dependencies.error_response("invalid_field", str(error), 400)
    if updated is None:
        return dependencies.error_response("not_found", f"路况事件 {condition_id} 不存在", 404)
    updated["type_label"] = dependencies.condition_labels.get(
        updated.get("type"), updated.get("type"),
    )
    return dependencies.success_response({"condition": updated})
