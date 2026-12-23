from types import SimpleNamespace

from api.route_publication import (
    RoutePublicationDependencies,
    build_verified_route_publication,
    verify_direct_route_paths,
    verify_displayed_route_geometry,
)


def _inputs():
    return {
        "graph": object(),
        "route_result": {
            "recommended_edges": [(1, 2, 0)],
            "shortest_edges": [(1, 2, 1)],
            "recommended_length_m": 120.0,
            "shortest_length_m": 100.0,
            "duration_min": 3.0,
            "shortest_duration_min": 2.5,
            "mode": "walk",
            "shortest_baseline_feasible": False,
        },
        "route_state": {"road_condition_version": "roads-v1"},
        "road_conditions": [],
        "start_node": 1,
        "end_node": 2,
        "weather_info": None,
    }


def test_direct_route_publication_checks_both_paths_and_marks_budget_scope():
    calls = []

    def verifier(_graph, audit_input, **kwargs):
        calls.append((audit_input, kwargs))
        return {"status": "pass", "valid": True, "issues": []}

    report = verify_direct_route_paths(**_inputs(), verify_route_result=verifier)

    assert report["checked_paths"] == ["recommended", "shortest"]
    assert [call[0]["recommended_edge_ids"] for call in calls] == [
        [(1, 2, 0)], [(1, 2, 1)],
    ]
    assert calls[0][1]["enforce_budgets"] is True
    assert calls[1][1]["enforce_budgets"] is False
    assert all(call[0]["road_condition_version"] == "roads-v1" for call in calls)


def test_direct_route_publication_identifies_the_failed_alternative():
    calls = []

    def verifier(_graph, _audit_input, **_kwargs):
        calls.append(True)
        return {"status": "pass" if len(calls) == 1 else "fail", "issues": ["missing_edge"]}

    report = verify_direct_route_paths(**_inputs(), verify_route_result=verifier)

    assert report["status"] == "fail"
    assert report["path"] == "shortest"
    assert report["issues"] == ["missing_edge"]
    assert len(calls) == 2


def test_direct_route_publication_fails_closed_when_verifier_raises():
    def verifier(*_args, **_kwargs):
        raise RuntimeError("verifier unavailable")

    report = verify_direct_route_paths(**_inputs(), verify_route_result=verifier)

    assert report["status"] == "unknown"
    assert report["path"] == "recommended"
    assert report["issues"] == ["verification_unavailable"]


def test_displayed_route_geometry_checks_each_public_path():
    calls = []

    def verifier(_graph, edge_ids, coordinates):
        calls.append((edge_ids, coordinates))
        return {"status": "pass", "issues": []}

    report = verify_displayed_route_geometry(
        object(),
        [("recommended", [1], [{"x": 1}]), ("shortest", [2], [{"x": 2}])],
        verify_display_geometry=verifier,
    )

    assert calls == [([1], [{"x": 1}]), ([2], [{"x": 2}])]
    assert report == {"status": "pass", "checked_paths": ["recommended", "shortest"]}


def test_displayed_route_geometry_stops_at_the_first_failed_path():
    calls = []

    def verifier(_graph, edge_ids, _coordinates):
        calls.append(edge_ids)
        return {
            "status": "unknown" if edge_ids == [1] else "pass",
            "issues": ["geometry_unknown"] if edge_ids == [1] else [],
        }

    report = verify_displayed_route_geometry(
        object(),
        [("recommended", [1], []), ("shortest", [2], [])],
        verify_display_geometry=verifier,
    )

    assert calls == [[1]]
    assert report == {
        "status": "unknown", "path": "recommended", "issues": ["geometry_unknown"],
    }


def _publication_dependencies(*, geometry_status="pass"):
    calls = []

    def prepare_parts(graph, route_result, **kwargs):
        calls.append("prepare")
        return SimpleNamespace(
            recommended_edges=route_result["recommended_edges"],
            shortest_edges=route_result["shortest_edges"],
            recommended_coords=[{"point": "recommended"}],
            shortest_coords=[{"point": "shortest"}],
            steps=None,
            resolved_weights={"distance": 1},
        )

    def convert_coordinates(parts, _dependencies):
        calls.append("convert")
        return parts

    def build_steps(parts, _graph, _route_result, **_kwargs):
        calls.append("steps")
        parts.steps = [{"instruction": "go"}]
        return parts

    def build_fields(_route_result, _parts, **kwargs):
        calls.append("fields")
        return {
            "recommended_edge_ids": [(1, 2, 0)],
            "shortest_edge_ids": [(1, 2, 1)],
            "weather": kwargs["weather"],
            "endpoint_access": kwargs["endpoint_access"],
            "strategy": kwargs["strategy"],
            "road_condition_version": kwargs["road_condition_version"],
        }

    def verify_geometry(_graph, _edges, _coords):
        return {"status": geometry_status, "issues": ["geometry_issue"]}

    dependencies = RoutePublicationDependencies(
        response_dependencies=object(),
        verify_display_geometry=verify_geometry,
        prepare_response_parts=prepare_parts,
        convert_response_coordinates=convert_coordinates,
        build_route_steps=build_steps,
        build_response_fields=build_fields,
        weather_public=lambda snapshot: snapshot["live"] if snapshot else None,
        current_condition_version=lambda events: f"roads-{len(events)}",
        route_condition_notices=lambda *_args: ([{"id": "event-1"}], None),
        get_routing_index=lambda _graph: SimpleNamespace(
            for_mode=lambda mode: SimpleNamespace(graph=f"{mode}-graph"),
        ),
        issue_reuse_certificate=lambda *args, **kwargs: {
            "verified": kwargs["verified"],
            "proof_identity": kwargs["proof_identity"],
        },
        authenticated_proof_identity=lambda: "proof-1",
        normalize_timings=lambda _timings, **_kwargs: {
            "graph_prepare": 1.0, "poi_resolution": 2.0, "response_build": 3.0,
        },
        max_snap_m=25.0,
    )
    return dependencies, calls


def _publish(dependencies):
    return build_verified_route_publication(
        object(),
        {"recommended_edges": [(1, 2, 0)], "shortest_edges": [(1, 2, 1)],
         "mode": "walk", "timings_ms": {}},
        {"road_condition_version": "roads-v1"},
        {"status": "pass"},
        [{"id": "event-1"}],
        travel_mode="walk",
        end_name="终点",
        weather_snapshot={"live": {"weather": "rain"}},
        endpoint_access={"start": {"name": "起点"}},
        strategy={"name": "distance_first"},
        response_started=0.0,
        api_graph_prepare_ms=4.0,
        poi_resolution_ms=5.0,
        dependencies=dependencies,
    )


def test_verified_route_publication_builds_response_and_issues_certificate():
    dependencies, calls = _publication_dependencies()

    result = _publish(dependencies)

    assert result.error_payload is None
    assert result.response["route_verification"]["display_geometry_checked"] == [
        "recommended", "shortest",
    ]
    assert result.response["route_events"] == [{"id": "event-1"}]
    assert result.response["road_condition_version"] == "roads-1"
    assert result.response["route_state"] == {
        "verified": True, "proof_identity": "proof-1",
    }
    assert calls == ["prepare", "convert", "steps", "fields"]


def test_verified_route_publication_returns_503_on_geometry_failure():
    dependencies, calls = _publication_dependencies(geometry_status="unknown")

    result = _publish(dependencies)

    assert result.response is None
    assert result.error_status == 503
    assert result.error_payload["error"] == "route_verification_unknown"
    assert result.error_payload["route_verification"]["path"] == "recommended"
    assert calls == ["prepare", "convert"]
