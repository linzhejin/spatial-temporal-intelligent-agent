"""Validate road binding and atomically adopt reviewed road clues."""

from __future__ import annotations

import hmac
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from spatial import road_clues
from spatial.road_clues import (
    ClueNotPublishable,
    ClueSourceUnavailable,
    ClueStoreUnavailable,
)


@dataclass(frozen=True)
class RoadClueAdoptionDependencies:
    ensure_network: Callable[[], tuple[Any, Any]]
    parse_edge_ref: Callable[[Any], tuple]
    snap_to_edge: Callable[..., dict | None]
    snap_max_dist_m: float
    directional_corridor_edges: Callable[..., Any]
    binding_error_type: type[Exception]
    road_binding_token: Callable[..., str]
    vision_clue_blocker: Callable[[dict], tuple[str, int] | None]
    condition_labels: dict[str, str]
    clue_public: Callable[..., dict]
    clue_failure: Callable[[Exception], Any]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]


def adopt_road_clue(
    clue_id: str,
    body: dict,
    identity: str,
    options: Any,
    *,
    dependencies: RoadClueAdoptionDependencies,
):
    """Check the selected edge and publish clue records under the clue lock."""
    try:
        lng, lat = float(body.get("lng")), float(body.get("lat"))
    except (TypeError, ValueError):
        return dependencies.error_response(
            "invalid_lnglat", "请先在候选路段上确认吸附点", 400,
        )
    if not (math.isfinite(lng) and math.isfinite(lat)):
        return dependencies.error_response("invalid_lnglat", "吸附点坐标无效", 400)

    try:
        edge_ref = dependencies.parse_edge_ref(body.get("edge_ref"))
    except ValueError:
        return dependencies.error_response(
            "invalid_edge_ref", "道路标识无效，请重新选择候选路段", 400,
        )
    graph, error = dependencies.ensure_network()
    if error:
        return error
    if not graph.has_edge(*edge_ref):
        return dependencies.error_response(
            "road_binding_changed", "道路已变化，请重新选择候选路段", 409,
        )
    snap = dependencies.snap_to_edge(graph, lng, lat, edge_ref=edge_ref)
    if snap is None:
        return dependencies.error_response(
            "too_far_from_road",
            f"吸附点离道路超过 {int(dependencies.snap_max_dist_m)} 米",
            400,
        )

    direction = options.direction
    if direction != "both":
        try:
            if not dependencies.directional_corridor_edges(graph, snap, direction):
                return dependencies.error_response(
                    "direction_unavailable", "所选方向没有可确认的路段", 422,
                )
        except dependencies.binding_error_type:
            return dependencies.error_response(
                "direction_unverifiable", "无法可靠确认所选方向", 422,
            )

    supplied_token = body.get("binding_token")
    expected_token = dependencies.road_binding_token(graph, snap, direction)
    if (
        not isinstance(supplied_token, str)
        or not re.fullmatch(r"[0-9a-f]{64}", supplied_token)
        or not hmac.compare_digest(supplied_token, expected_token)
    ):
        return dependencies.error_response(
            "road_binding_changed", "道路绑定已变化，请重新选择候选路段", 409,
        )

    clue_ids = body.get("clue_ids") or []
    if not isinstance(clue_ids, list) or any(not isinstance(item, str) for item in clue_ids):
        return dependencies.error_response("invalid_clue_ids", "合并线索列表无效", 400)

    try:
        # Recheck source state under the same lock held through adoption.
        with road_clues.clue_store_lock():
            requested_ids = [clue_id, *clue_ids]
            clues = [road_clues.get_clue(item) for item in requested_ids]
            for requested_id, clue in zip(requested_ids, clues):
                if clue is None:
                    raise KeyError(requested_id)
                blocker = dependencies.vision_clue_blocker(clue)
                if blocker is not None:
                    return dependencies.error_response(
                        "clue_source_not_publishable", blocker[0], blocker[1],
                    )
            condition, adopted, already = road_clues.adopt_clues(
                clue_id,
                clue_ids,
                edge=snap,
                cond_type=options.cond_type,
                name=body.get("name") or "",
                description=body.get("description") or "",
                start_time=body.get("start_time"),
                end_time=body.get("end_time"),
                action=options.action,
                affected_modes=options.affected_modes,
                cost_multiplier=options.cost_multiplier,
                blocked_modes=options.blocked_modes,
                direction=direction,
                review_note=body.get("review_note"),
                actor=identity,
            )
    except KeyError:
        return dependencies.error_response("clue_not_found", "线索不存在", 404)
    except ClueSourceUnavailable as error:
        return dependencies.clue_failure(error)
    except (ClueStoreUnavailable, ClueNotPublishable, ValueError) as error:
        return dependencies.clue_failure(error)

    condition["type_label"] = dependencies.condition_labels.get(
        options.cond_type, options.cond_type,
    )
    return dependencies.success_response({
        "condition": condition,
        "snap": snap,
        "clues": [dependencies.clue_public(row, detail=True) for row in adopted],
        "already_adopted": already,
    }, status=200 if already else 201)
