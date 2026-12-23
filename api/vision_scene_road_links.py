"""Match reusable vision-scene regions to the current campus road graph."""

from __future__ import annotations

from typing import Any, Callable


class VisionSceneRoadLinkError(ValueError):
    """A scene region cannot be safely linked to a current campus road."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


def attach_scene_road_links(
    regions: list[dict],
    graph: Any,
    *,
    campus_bounds: dict[str, float],
    max_snap_distance_m: float,
    snap_to_edge: Callable[..., dict | None],
) -> list[dict]:
    """Attach verified edge data to each scene region that requires a road link."""
    for region in regions:
        point = region["road_point_gcj"]
        lng, lat = point["lng"], point["lat"]
        if not (campus_bounds["west"] - .01 <= lng <= campus_bounds["east"] + .01
                and campus_bounds["south"] - .01 <= lat <= campus_bounds["north"] + .01):
            raise VisionSceneRoadLinkError(
                "vision_scene_road_link_required", "道路绑定点需要落在校园道路范围附近。",
            )
        snap = snap_to_edge(graph, lng, lat)
        if not snap or float(snap.get("dist_m", float("inf"))) > max_snap_distance_m:
            raise VisionSceneRoadLinkError(
                "vision_scene_road_link_required",
                "观察区域绑定点没有匹配到足够近的校园道路，请在地图上重新选路。",
            )
        region["road_link"] = {
            "edges": snap.get("edges"),
            "road_name": snap.get("road_name"),
            "geometry_gcj": snap.get("geometry_gcj"),
            "snap_lng_gcj": snap.get("snap_lng_gcj"),
            "snap_lat_gcj": snap.get("snap_lat_gcj"),
            "dist_m": snap.get("dist_m"),
            "chain_length_m": snap.get("chain_length_m"),
        }
    return regions
