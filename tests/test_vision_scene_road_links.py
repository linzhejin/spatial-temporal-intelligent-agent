"""Tests for attaching reusable-scene observation regions to road edges."""

from __future__ import annotations

import pytest

from api.vision_scene_road_links import VisionSceneRoadLinkError, attach_scene_road_links


BOUNDS = {"west": 114.0, "east": 115.0, "south": 30.0, "north": 31.0}


def test_attach_scene_road_links_persists_the_server_matched_road():
    region = {"kind": "vehicle_lane", "road_point_gcj": {"lng": 114.5, "lat": 30.5}}
    matched = {
        "edges": [[1, 2, 0]], "road_name": "樱园路", "dist_m": 2.0,
        "geometry_gcj": [[114.5, 30.5], [114.51, 30.51]],
        "snap_lng_gcj": 114.5, "snap_lat_gcj": 30.5, "chain_length_m": 88.0,
    }
    calls = []

    result = attach_scene_road_links(
        [region], "graph", campus_bounds=BOUNDS, max_snap_distance_m=8,
        snap_to_edge=lambda graph, lng, lat: calls.append((graph, lng, lat)) or matched,
    )

    assert len(result) == 1
    assert result[0] is region
    assert calls == [("graph", 114.5, 30.5)]
    assert region["road_link"] == matched


@pytest.mark.parametrize("point, match", [
    ({"lng": 115.1, "lat": 30.5}, {"edges": [[1, 2, 0]], "dist_m": 1}),
    ({"lng": 114.5, "lat": 30.5}, {"edges": [[1, 2, 0]], "dist_m": 9}),
    ({"lng": 114.5, "lat": 30.5}, None),
])
def test_attach_scene_road_links_rejects_unmatched_or_distant_points(point, match):
    with pytest.raises(VisionSceneRoadLinkError) as error:
        attach_scene_road_links(
            [{"kind": "vehicle_lane", "road_point_gcj": point}],
            "graph", campus_bounds=BOUNDS, max_snap_distance_m=8,
            snap_to_edge=lambda *_args: match,
        )

    assert error.value.code == "vision_scene_road_link_required"
    assert error.value.status == 400
