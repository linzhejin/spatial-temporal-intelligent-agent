from api.route_response import (
    RouteResponseDependencies,
    build_route_response_fields,
    build_route_steps,
    convert_route_response_coordinates,
    prepare_route_response_parts,
)
from api.legacy_route_response import (
    LegacyRouteResponseDependencies,
    build_legacy_chat_route_response,
)


def test_shared_route_response_keeps_route_metrics_and_delays_steps_until_requested():
    calls = []
    route_result = {
        "recommended": [1, 2],
        "shortest": [1, 3],
        "recommended_edges": [(1, 2, 0)],
        "shortest_edges": [(1, 3, 0)],
        "applied_weights": {"distance": 1.0},
        "max_len": 400.0,
        "filter_status": "ok",
        "overlap_rate": 0.75,
        "recommended_length_m": 400.0,
        "shortest_length_m": 360.0,
        "length_capped": False,
        "degraded": False,
        "mode": "walk",
        "duration_min": 5.0,
        "shortest_duration_min": 4.5,
        "speed_kmh": 4.8,
    }
    dependencies = RouteResponseDependencies(
        path_to_coords=lambda _graph, nodes, _edges: [{"node": node} for node in nodes],
        compute_route_costs=lambda *_args: {"distance": 0.5},
        find_pois_along_route=lambda *_args: [{"name": "樱顶"}],
        coords_to_gcj=lambda points: [{**point, "display_crs": "GCJ02"} for point in points],
        build_steps_gcj=lambda _graph, _nodes, mode, **kwargs: (
            calls.append((mode, kwargs)) or [{"type": "depart"}]
        ),
    )

    parts = prepare_route_response_parts(
        object(), route_result, travel_mode="walk", end_name="樱顶", dependencies=dependencies,
    )
    assert calls == []
    parts = convert_route_response_coordinates(parts, dependencies)
    assert parts.recommended_coords[0]["display_crs"] == "GCJ02"
    assert parts.shortest_coords[0]["display_crs"] == "GCJ02"
    parts = build_route_steps(
        parts, object(), route_result,
        travel_mode="walk", end_name="樱顶", dependencies=dependencies,
    )
    response = build_route_response_fields(
        route_result, parts,
        weather={"status": "fresh"},
        endpoint_access={"start": {"name": "珞珈门"}},
        max_snap_m=80.0,
        strategy={"name": "shortest"},
        mode="walk",
        road_condition_version="road-v1",
        include_road_condition_version=True,
    )

    assert calls == [("walk", {"end_name": "樱顶", "route_edges": [(1, 2, 0)]})]
    assert response["recommended_edge_ids"] == [(1, 2, 0)]
    assert response["shortest_edge_ids"] == [(1, 3, 0)]
    assert response["costs"] == {"distance": 0.5}
    assert response["pois"] == [{"name": "樱顶"}]
    assert response["duration_min"] == 5.0
    assert response["weather"] == {"status": "fresh"}
    assert response["endpoint_access"] == {
        "start": {"name": "珞珈门"}, "max_snap_m": 80.0,
    }
    assert response["road_condition_version"] == "road-v1"


def test_legacy_chat_response_preserves_selected_strategy_and_route_state():
    route_result = {
        "recommended": [1, 2],
        "shortest": [1, 2],
        "recommended_edges": [(1, 2, 0)],
        "shortest_edges": [(1, 2, 0)],
        "applied_weights": {"distance": 1.0},
        "max_len": 400.0,
        "filter_status": "ok",
        "overlap_rate": 1.0,
        "recommended_length_m": 400.0,
        "shortest_length_m": 400.0,
        "length_capped": False,
        "degraded": False,
        "duration_min": 5.0,
        "shortest_duration_min": 5.0,
        "speed_kmh": 4.8,
        "timings_ms": {},
    }
    response_dependencies = RouteResponseDependencies(
        path_to_coords=lambda _graph, nodes, _edges: [{"node": node} for node in nodes],
        compute_route_costs=lambda *_args: {},
        find_pois_along_route=lambda *_args: [],
        coords_to_gcj=lambda points: points,
        build_steps_gcj=lambda *_args, **_kwargs: [],
    )
    strategy = {"name": "shortest", "source": "explicit_nl"}
    state_kwargs = {}
    dependencies = LegacyRouteResponseDependencies(
        route_response=response_dependencies,
        generate_explanation=lambda *_args: "route ready",
        generate_suggestions=lambda *_args: [],
        weather_public=lambda _snapshot: None,
        max_endpoint_snap_m=80.0,
        route_condition_notices=lambda *_args: ([], None),
        get_routing_index=lambda _graph: type(
            "RoutingIndex", (), {"for_mode": lambda _self, _mode: type("Mode", (), {"graph": object()})()}
        )(),
        build_route_state=lambda **kwargs: state_kwargs.update(kwargs) or {"kind": kwargs["route_kind"]},
        current_data_version=lambda _graph: "data-v1",
        current_road_condition_version=lambda _conditions: "roads-v1",
            normalize_timings=lambda value=None, **kwargs: {
                **(value or {}),
                "response_build": (value or {}).get("response_build", 0.0),
                "agent": kwargs.get("agent", (value or {}).get("agent", 0.0)),
            },
        success_response=lambda value: value,
        logger=type("Logger", (), {"warning": lambda *_args: None})(),
        perf_counter=iter([10.0, 10.25]).__next__,
    )

    response = build_legacy_chat_route_response(
        object(), route_result,
        query="start to end",
        intent_data={"task_type": "route", "weight_source": "explicit_nl"},
        start={"name": "start"},
        end={"name": "end"},
        end_poi={"name": "end"},
        constraints={},
        weights={"distance": 1.0},
        strategy=strategy,
        travel_mode="walk",
        weather_snapshot=None,
        endpoint_access={"start": {}, "end": {}},
        route_conditions=[],
        fallback_agent_ms=3.0,
        dependencies=dependencies,
    )

    assert response["strategy"] == strategy
    assert response["route_state"] == {"kind": "direct"}
    assert state_kwargs["strategy"] == strategy
    assert state_kwargs["data_version"] == "data-v1"
    assert state_kwargs["road_condition_version"] == "roads-v1"
    assert response["timings_ms"]["response_build"] == 250.0
