"""Normalize and validate administrator requests for reusable vision scenes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable, Collection


@dataclass(frozen=True)
class VisionSceneRequestDependencies:
    """Scene-specific validators and HTTP error factory supplied by the API layer."""

    error_response: Callable[..., Any]
    valid_anchor: Callable[[Any], dict]
    normalize_signature: Callable[[Any], Any]
    parse_regions: Callable[[Any], list[dict]]
    scene_error_type: type[Exception]
    linked_region_kinds: Collection[str]


def prepare_vision_scene_request(body, *, dependencies: VisionSceneRequestDependencies):
    """Return validated scene fields and an HTTP error response, if invalid."""
    if not isinstance(body, dict):
        return None, dependencies.error_response(
            "invalid_observation_metadata", "观察场景请求内容无效。", 400,
        )

    name = str(body.get("name") or "").strip()
    if not 1 <= len(name) <= 100:
        return None, dependencies.error_response(
            "invalid_scene_name", "场景名称需要为 1 到 100 个字符。", 400,
        )
    update_scene_id = str(body.get("scene_id") or "").strip() or None
    if update_scene_id:
        try:
            uuid.UUID(update_scene_id)
        except (ValueError, TypeError):
            return None, dependencies.error_response(
                "vision_scene_not_found", "观察场景不存在，请刷新场景列表。", 404,
            )

    try:
        anchor_gcj = dependencies.valid_anchor(body.get("anchor_gcj"))
        signature = dependencies.normalize_signature(body.get("frame_signature"))
        regions = dependencies.parse_regions(body.get("observation_regions"))
    except dependencies.scene_error_type as error:
        return None, dependencies.error_response(error.code, str(error), error.status)
    except (TypeError, ValueError) as error:
        return None, dependencies.error_response(
            "invalid_observation_metadata", str(error), 400,
        )

    if not regions:
        return None, dependencies.error_response(
            "vision_scene_regions_required", "请先圈选至少一个观察区域。", 400,
        )

    return {
        "name": name,
        "update_scene_id": update_scene_id,
        "anchor_gcj": anchor_gcj,
        "signature": signature,
        "regions": regions,
        "linked_regions": [
            region for region in regions
            if region["kind"] in dependencies.linked_region_kinds
        ],
        "camera_stabilized": body.get("camera_stabilized") is True,
    }, None
