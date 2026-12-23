from agents.planner_tool_observations import PlannerToolObservations


def test_route_and_place_artifacts_are_collected_with_result_identity():
    state = PlannerToolObservations()
    route = {"route_id": "route-1"}
    candidates = [{"poi_id": "poi-1"}]
    clarify = {"question": "选一个地点"}
    suggestions = [{"query": "查天气"}]
    comparison = {"preferred": "flat"}
    result = {"ok": True}
    artifact = {
        "route": route, "route_kind": "direct", "candidates": candidates,
        "clarify": clarify, "suggestions": suggestions,
        "route_comparison": comparison,
    }

    state.record_tool_result("plan_route", {"end": "B"}, result, artifact, route_tool=True)

    assert state.executed_tool_names == {"plan_route"}
    assert state.artifact_route is route
    assert state.route_kind == "direct"
    assert state.artifact_candidates is candidates
    assert state.artifact_clarify is clarify
    assert state.artifact_suggestions is suggestions
    assert state.artifact_route_comparison is comparison
    assert next(iter(state.last_tool_results.values())) is result

    details = {"name": "地点详情"}
    resolved = {"poi_id": "poi-2"}
    state.record_tool_result("get_place_details", {"id": "poi-1"}, details, None)
    state.record_tool_result("resolve_poi", {"name": "地点2"}, resolved, None)
    assert next(iter(state.place_detail_results.values())) is details
    assert next(iter(state.resolved_poi_results.values())) is resolved


def test_weather_and_road_condition_success_and_failure_are_tracked_separately():
    state = PlannerToolObservations()
    weather = {"weather": "晴"}
    conditions = {"conditions": []}

    state.record_tool_result("get_weather", {}, weather, None)
    state.record_tool_result("list_road_conditions", {}, conditions, None)

    assert state.weather_result is weather
    assert state.weather_tool_failed is False
    assert state.road_condition_result is conditions
    assert state.road_condition_failed is False

    state.record_tool_result("get_weather", {}, {"error": "unavailable"}, None)
    state.record_tool_result("list_road_conditions", {}, {"error": "unavailable"}, None)

    assert state.weather_result is None
    assert state.weather_tool_failed is True
    assert state.road_condition_result is None
    assert state.road_condition_failed is True


def test_multiple_routes_in_a_sequential_request_are_flagged():
    state = PlannerToolObservations()
    first_route = {"route_id": "first"}

    state.record_tool_result("plan_route", {}, {"ok": True}, {"route": first_route}, route_tool=True)
    state.record_tool_result(
        "plan_route", {}, {"error": "route_not_found"}, None,
        route_tool=True, sequential_route_request=True,
    )
    second_route = {"route_id": "second"}
    state.record_tool_result(
        "plan_route", {}, {"ok": True}, {"route": second_route}, route_tool=True,
    )

    assert state.multiple_route_artifacts is True
    assert state.artifact_route is second_route


def test_no_path_recording_is_limited_to_unverified_direct_route_failure():
    state = PlannerToolObservations()
    no_path = {
        "error": "route_not_found",
        "reason_code": "graph_no_path",
        "route_request": {"start": {}, "end": {}},
    }

    state.record_no_path_result("plan_route", no_path)
    assert state.no_path_result is no_path
    state.record_no_path_result("plan_via_route", no_path)
    state.record_no_path_result("plan_route", no_path, verification_failure={"error": "failed"})
    assert state.no_path_result is no_path


def test_verification_failure_discards_only_the_unverified_route_artifact():
    state = PlannerToolObservations()
    route = {"route_id": "unverified"}
    candidates = [{"poi_id": "poi-1"}]
    state.record_tool_result(
        "plan_route", {}, {"ok": True},
        {"route": route, "route_kind": "direct", "clarify": {"question": "old"},
         "candidates": candidates}, route_tool=True,
    )

    state.discard_unverified_route()

    assert state.artifact_route is None
    assert state.route_kind is None
    assert state.artifact_clarify is None
    assert state.artifact_candidates is candidates
