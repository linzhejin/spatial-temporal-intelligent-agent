"""Resolve a saved vision scene and verify it against current media and roads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection


@dataclass(frozen=True)
class VisionSceneResolutionDependencies:
    database_url: str | None
    initialize_database: Callable[[str | None], None]
    get_scene: Callable[[str | None, str], dict | None]
    media_signature: Callable[[Path, str], str]
    signature_hamming_distance: Callable[[str, str], int]
    max_signature_distance: int
    valid_anchor: Callable[[Any], dict]
    parse_regions: Callable[[Any], list[dict]]
    linked_region_kinds: Collection[str]
    ensure_network: Callable[[], tuple[Any, Any]]
    snap_to_edge: Callable[..., dict | None]
    campus_bounds: dict[str, float]
    scene_error_type: type[Exception]
    logger: Any


def resolve_reusable_vision_scene(
    scene_id: str,
    media_path: Path,
    media_kind: str,
    *,
    anchor_override=None,
    camera_stabilized_override=None,
    observation_regions_override=None,
    dependencies: VisionSceneResolutionDependencies,
) -> dict:
    """Load a saved scene and ensure its view and road bindings remain valid."""
    scene_error = dependencies.scene_error_type
    try:
        dependencies.initialize_database(dependencies.database_url)
        scene = dependencies.get_scene(dependencies.database_url, scene_id)
        if not scene:
            raise scene_error(
                "vision_scene_not_found", "观察场景不存在，请重新选择场景。", 404,
            )
        actual_signature = dependencies.media_signature(media_path, media_kind)
        distance = dependencies.signature_hamming_distance(
            scene["frame_signature"], actual_signature,
        )
        if distance > dependencies.max_signature_distance:
            raise scene_error(
                "vision_scene_view_mismatch",
                f"当前画面与“{scene['name']}”差异较大（指纹差异 {distance}/64），"
                "请重新圈选区域或换用匹配机位。",
            )
        anchor_gcj = dependencies.valid_anchor(
            anchor_override if anchor_override is not None else scene.get("anchor_gcj"),
        )
        camera_stabilized = (
            bool(camera_stabilized_override) if camera_stabilized_override is not None
            else bool(scene.get("camera_stabilized"))
        )
        regions = dependencies.parse_regions(
            observation_regions_override if observation_regions_override is not None
            else scene.get("observation_regions"),
        )
        if not regions:
            raise scene_error(
                "vision_scene_regions_required", "观察场景没有可用区域，请重新圈选。", 400,
            )
        needs_graph = any(
            region["kind"] in dependencies.linked_region_kinds for region in regions
        )
        graph = dependencies.ensure_network()[0] if needs_graph else None
        for region in regions:
            if region["kind"] not in dependencies.linked_region_kinds:
                continue
            expected = region.get("road_link") or {}
            point = region["road_point_gcj"]
            bounds = dependencies.campus_bounds
            if not (bounds["west"] - .01 <= point["lng"] <= bounds["east"] + .01
                    and bounds["south"] - .01 <= point["lat"] <= bounds["north"] + .01):
                raise scene_error(
                    "vision_scene_road_link_required",
                    "观察区域道路点位不在校园范围附近。", 400,
                )
            current = dependencies.snap_to_edge(graph, point["lng"], point["lat"])
            if not current:
                raise scene_error(
                    "vision_scene_road_stale", "场景绑定的道路已无法匹配，请重新绑定后再用。",
                )
            expected_edges = expected.get("edges")
            if (not expected_edges
                    or json.dumps(expected_edges, sort_keys=True)
                    != json.dumps(current.get("edges"), sort_keys=True)):
                raise scene_error(
                    "vision_scene_road_stale",
                    "路网已变化，场景中的道路绑定已过期，请重新绑定。",
                )
            region["road_link"] = {
                "edges": current.get("edges"),
                "road_name": current.get("road_name"),
                "geometry_gcj": current.get("geometry_gcj"),
                "snap_lng_gcj": current.get("snap_lng_gcj"),
                "snap_lat_gcj": current.get("snap_lat_gcj"),
                "dist_m": current.get("dist_m"),
                "chain_length_m": current.get("chain_length_m"),
            }
        return {
            "scene_id": str(scene["scene_id"]),
            "anchor_gcj": anchor_gcj,
            "camera_stabilized": camera_stabilized,
            "observation_regions": regions,
            "signature_distance": distance,
        }
    except scene_error:
        raise
    except (ValueError, RuntimeError):
        raise
    except Exception as error:
        dependencies.logger.exception("读取或核对无人机观察场景失败")
        raise scene_error(
            "vision_scene_unavailable", "观察场景暂时无法核对，请稍后重试。", 503,
        ) from error
