from agents import planner_route_preflight as preflight


def _dependencies(**overrides):
    values = {
        "max_via_points": 5,
        "route_weather": lambda *_args: {},
        "execute_tool": lambda *_args: {},
        "normalize_timings": lambda value, *_args: value,
        "build_route_message": lambda *_args: "route",
        "road_condition_feedback": lambda *_args: "",
        "route_verification_failure_response": lambda *_args: {},
        "add_route_weather": lambda response, *_args: response,
        "named_destination_followup": lambda *_args: None,
        "explicit_start_name": lambda *_args: None,
        "continuation_start": lambda *_args: None,
        "recommendation_near_reference_from_text": lambda *_args: None,
        "ordered_via_request": lambda *_args: None,
        "named_via_request": lambda *_args: None,
        "find_poi_ambiguous": lambda *_args: (None, []),
        "place_request_state": lambda *_args: {},
        "detect_strategy_hint": lambda *_args: None,
        "explicit_route_edit": lambda *_args: None,
        "replan_tool_request": lambda *_args: {},
        "ordered_spatial_reference_unverified": lambda _query: False,
    }
    values.update(overrides)
    return preflight.PlannerRoutePreflightDependencies(**values)


def test_unverified_ordered_reference_stops_before_route_dispatch():
    response = preflight.handle_route_preflight(
        "先去湖边再到那里",
        {},
        coord_start=None,
        coord_end=None,
        coord_waypoints=None,
        travel_mode=None,
        uid=None,
        dependencies=_dependencies(ordered_spatial_reference_unverified=lambda _query: True),
    )

    assert response["response_kind"] == "clarify"
    assert response["needs_input"] is True
    assert response["turns"] == 0


def test_preflight_returns_followup_before_route_edit(monkeypatch):
    marker = {"response_kind": "route_followup"}
    monkeypatch.setattr(preflight.map_coordinate_route, "handle", lambda *_args: None)
    monkeypatch.setattr(preflight.place_route_followup_flow, "handle", lambda *_args: marker)
    monkeypatch.setattr(
        preflight.place_route_edit_flow,
        "handle",
        lambda *_args: (_ for _ in ()).throw(AssertionError("edit flow should not run")),
    )

    response = preflight.handle_route_preflight(
        "从东门出发",
        {"active_task_request": "去图书馆"},
        coord_start=None,
        coord_end=None,
        coord_waypoints=None,
        travel_mode=None,
        uid="user-1",
        dependencies=_dependencies(),
    )

    assert response is marker
