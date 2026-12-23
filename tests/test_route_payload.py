from __future__ import annotations

from agents.route_payload import RoutePayloadDependencies, build_route_payload


def test_build_route_payload_preserves_route_schema_and_public_metrics():
    dependencies = RoutePayloadDependencies(
        environment_summary=lambda graph, nodes, edges: {
            "greenery_level_avg": 1.23456,
            "greenery_ndvi_avg": 0.123456,
            "greenery_coverage": 0.87654,
        },
        path_to_coords=lambda graph, nodes, edges: [(nodes, edges)],
        coords_to_public=lambda coords: [("public", coords)],
        build_steps=lambda graph, nodes, mode, **kwargs: [{
            "mode": mode,
            "end_name": kwargs["end_name"],
            "route_edges": kwargs["route_edges"],
        }],
        pois_along_route=lambda graph, nodes: [{"name": "图书馆"}],
        normalize_timings=lambda timings: {"response_build": 0.0, **(timings or {})},
        speeds_kmh={"walk": 4.8},
    )
    result = {
        "recommended": [1, 2],
        "shortest": [1, 3, 2],
        "recommended_edges": ["e12"],
        "shortest_edges": ["e13", "e32"],
        "filter_status": "ok",
        "overlap_rate": 0.25,
        "recommended_length_m": 100.0,
        "shortest_length_m": 90.0,
        "duration_min": 2.0,
        "shortest_duration_min": 1.8,
        "degraded": False,
        "length_capped": False,
        "mode": "walk",
        "timings_ms": {"search": 3.0},
        "road_conditions_applied": ["event-1"],
        "pareto_frontier": [{"distance_m": 100}],
    }

    payload = build_route_payload(
        object(), result, "南门", "图书馆", "walk", dependencies=dependencies,
    )

    assert payload["start_name"] == "南门"
    assert payload["recommended"] == [("public", [([1, 2], ["e12"])])]
    assert payload["shortest_edge_ids"] == ["e13", "e32"]
    assert payload["steps"] == [{
        "mode": "walk", "end_name": "图书馆", "route_edges": ["e12"],
    }]
    assert payload["pois"] == [{"name": "图书馆"}]
    assert payload["greenery_level_avg_recommended"] == 1.235
    assert payload["greenery_ndvi_avg_recommended"] == 0.1235
    assert payload["greenery_coverage_recommended"] == 0.8765
    assert payload["speed_kmh"] == 4.8
    assert payload["road_conditions_applied"] == ["event-1"]
    assert payload["pareto_frontier"] == [{"distance_m": 100}]
    assert payload["timings_ms"]["search"] == 3.0


def test_build_route_payload_handles_missing_optional_metrics():
    dependencies = RoutePayloadDependencies(
        environment_summary=lambda *_args: {
            "greenery_level_avg": None,
            "greenery_ndvi_avg": None,
            "greenery_coverage": 0.0,
        },
        path_to_coords=lambda *_args: [],
        coords_to_public=lambda coords: coords,
        build_steps=lambda *_args, **_kwargs: [],
        pois_along_route=lambda *_args: [],
        normalize_timings=lambda _timings: {"response_build": 0.0},
        speeds_kmh={},
    )
    result = {
        "recommended": [], "shortest": [], "recommended_edges": [],
        "shortest_edges": [], "filter_status": "ok", "overlap_rate": 1.0,
        "recommended_length_m": 0.0, "shortest_length_m": 0.0,
        "duration_min": 0.0, "shortest_duration_min": 0.0,
        "degraded": False, "length_capped": False, "mode": "walk",
    }

    payload = build_route_payload(
        None, result, "起点", "终点", "walk", dependencies=dependencies,
    )

    assert payload["greenery_level_avg_recommended"] is None
    assert payload["greenery_ndvi_avg_recommended"] is None
    assert payload["greenery_coverage_recommended"] == 0.0
    assert payload["speed_kmh"] == 4.5
    assert payload["hard_budget_fallback"] is False
    assert payload["shortest_baseline_feasible"] is True
