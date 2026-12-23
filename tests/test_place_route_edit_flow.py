from agents import place_route_edit_flow


def _valid_via_route():
    return {
        "schema_version": 1,
        "route_id": "route-before",
        "route_kind": "via",
        "original_query": "从A经B到C",
        "start": {"name": "A", "type": "poi"},
        "end": {"name": "C", "type": "poi"},
        "via": {"name": "B", "type": "poi"},
        "tour": None,
        "legs": [],
        "travel_mode": "walk",
        "hard_constraints": {},
        "strategy": {"name": "shortest", "source": "button"},
    }


def _hooks(*, route=None, error=None, is_followup=True, destinations=None,
           explicit_edit=None):
    calls = []

    def execute_tool(name, args, context):
        calls.append((name, args, context))
        return (error or {"ok": True}), ({"route": route} if route else None)

    hooks = place_route_edit_flow.PlaceRouteEditHooks(
        is_route_followup=lambda _: is_followup,
        named_destination_followup=lambda _: destinations or [],
        detect_travel_mode=lambda _: ("bike", True),
        explicit_route_edit=lambda *_: explicit_edit,
        replan_tool_request=lambda state: ("plan_route", {"state": state}),
        route_weather=lambda _: {"weather": "晴"},
        execute_tool=execute_tool,
        normalize_timings=lambda timings, **_: {**(timings or {}), "agent_ms": 0.0},
        build_route_message=lambda _: "路线已更新。",
        road_condition_feedback=lambda *_: "路况已核对。",
        route_verification_failure_response=lambda result, **kwargs: {
            "response_kind": "clarify", "message": kwargs["message"], "route": None,
        },
        add_route_weather=lambda response, weather: {**response, "weather": weather},
    )
    return hooks, calls


def test_mode_followup_rebuilds_saved_route_and_preserves_weather():
    route = {"timings_ms": {"search_ms": 10}}
    previous = _valid_via_route()
    hooks, calls = _hooks(route=route)

    response = place_route_edit_flow.handle(
        place_route_edit_flow.PlaceRouteEditRequest(
            query="刚才的路线改成骑行", prior_route=previous,
            place_request=None, uid="user-1",
        ),
        hooks,
    )

    assert calls[0][0] == "plan_route"
    assert calls[0][1]["state"]["travel_mode"] == "bike"
    assert calls[0][2] == {
        "query": previous["original_query"], "uid": "user-1", "replan": True,
    }
    assert response["response_kind"] == "route"
    assert response["route_kind"] == "via"
    assert response["route"]["timings_ms"]["agent_ms"] == 0.0
    assert response["weather"] == {"weather": "晴"}


def test_spoken_route_edit_is_delegated_with_saved_route():
    route = {"timings_ms": {}}
    previous = {"route_kind": "via", "route_id": "old"}
    edited = {"route_kind": "via", "route_id": "new"}
    hooks, calls = _hooks(route=route, explicit_edit=edited)

    response = place_route_edit_flow.handle(
        place_route_edit_flow.PlaceRouteEditRequest(
            query="刚才的路线改为风景优先", prior_route=previous,
            place_request=None, uid=None,
        ),
        hooks,
    )

    assert calls[0][1]["state"] is edited
    assert calls[0][2]["query"] == "刚才的路线改为风景优先"
    assert response["message"] == "路线已更新。路况已核对。"


def test_route_edit_stops_when_independent_verification_fails():
    failure = {"error": "route_verification_failed"}
    previous = _valid_via_route()
    hooks, _ = _hooks(error=failure)

    response = place_route_edit_flow.handle(
        place_route_edit_flow.PlaceRouteEditRequest(
            query="刚才的路线改成骑行", prior_route=previous,
            place_request=None, uid=None,
        ),
        hooks,
    )

    assert response["response_kind"] == "clarify"
    assert response["route"] is None
    assert "没有显示路线" in response["message"]


def test_unrelated_turn_does_not_consume_the_request():
    hooks, calls = _hooks(is_followup=False)

    response = place_route_edit_flow.handle(
        place_route_edit_flow.PlaceRouteEditRequest(
            query="查一下天气", prior_route={"route_kind": "direct"},
            place_request=None, uid=None,
        ),
        hooks,
    )

    assert response is None
    assert calls == []
