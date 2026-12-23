"""Validate and resolve source metadata for a new road-condition request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoadConditionCreateRequest:
    body: dict[str, Any]
    condition_type: str
    name: str
    source: dict[str, Any] | None
    source_job_id: str | None
    assisted_flood_source: dict[str, Any] | None


@dataclass(frozen=True)
class RoadConditionCreateRejection:
    code: str
    message: str
    status: int


@dataclass(frozen=True)
class RoadConditionCreateDependencies:
    condition_directions: set[str]
    condition_effects: dict[str, Any]
    condition_actions: set[str]
    resolve_vision_source: Callable[..., Any]
    vision_source_dependencies: Any


def prepare_road_condition_create(
    body: Any,
    *,
    dependencies: RoadConditionCreateDependencies,
) -> RoadConditionCreateRequest | RoadConditionCreateRejection:
    """Validate creation fields and resolve optional reviewed-vision evidence."""
    if not isinstance(body, dict):
        return RoadConditionCreateRejection(
            "invalid_body", "请求体必须为 JSON 对象", 400,
        )

    condition_type = body.get("type")
    raw_name = body.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    longitude = body.get("lng")
    latitude = body.get("lat")
    action = body.get("action")
    direction = body.get("direction", "both")

    if not isinstance(direction, str) or direction not in dependencies.condition_directions:
        return RoadConditionCreateRejection(
            "invalid_direction", "请选择有效的道路影响方向。", 400,
        )
    if not condition_type or not name or longitude is None or latitude is None:
        return RoadConditionCreateRejection("missing_fields", "type, name, lng, lat 必填", 400)
    if not isinstance(condition_type, str) or condition_type not in dependencies.condition_effects:
        return RoadConditionCreateRejection(
            "invalid_type", f"未知路况类型: {condition_type}", 400,
        )
    if action is not None and (
            not isinstance(action, str) or action not in dependencies.condition_actions):
        return RoadConditionCreateRejection(
            "invalid_action", "路况影响动作只能是提示、缓行或禁止通行。", 400,
        )

    vision_source = dependencies.resolve_vision_source(
        body,
        condition_type,
        dependencies.vision_source_dependencies,
    )
    return RoadConditionCreateRequest(
        body=body,
        condition_type=condition_type,
        name=name,
        source=vision_source.source,
        source_job_id=vision_source.job_id,
        assisted_flood_source=vision_source.assisted_flood_source,
    )
