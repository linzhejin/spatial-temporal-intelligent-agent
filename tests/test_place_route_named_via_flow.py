from agents.place_route_named_via_flow import (
    PlaceRouteNamedViaHooks,
    PlaceRouteNamedViaRequest,
    handle,
)


def _hooks(execute_tool, calls):
    def detect_travel_mode(text):
        return ("bike", True) if "骑行" in text else ("walk", False)

    def route_weather(query):
        calls.append(("weather", query))
        return {"weather": "clear"}

    def add_route_weather(response, weather):
        return {**response, "weather": weather}

    return PlaceRouteNamedViaHooks(
        explicit_start_name=lambda text: "东门" if "东门" in text else "",
        continuation_start=lambda _text: "",
        detect_travel_mode=detect_travel_mode,
        route_weather=route_weather,
        execute_tool=execute_tool,
        normalize_timings=lambda value, agent: {"previous": value, "agent": agent},
        build_route_message=lambda _route: "路线已生成",
        road_condition_feedback=lambda _route, _query: "路况已核对",
        route_verification_failure_response=lambda result, message: {
            "response_kind": "chat", "message": message, "error": result["error"],
        },
        add_route_weather=add_route_weather,
    )


def _request(**overrides):
    values = {
        "query": "从南门先到图书馆，再到北门，骑行，避开台阶",
        "original_request": "从南门先到图书馆，再到北门",
        "named_via": {"start": "南门", "via": ["图书馆"], "end": "北门"},
        "coord_start": None,
        "travel_mode": "drive",
        "uid": "user-1",
    }
    values.update(overrides)
    return PlaceRouteNamedViaRequest(**values)


def test_named_via_executes_ordered_route_and_keeps_explicit_mode_and_constraints():
    calls = []
    route = {"timings_ms": {"path_search": 12}}

    def execute_tool(name, args, context):
        calls.append((name, args, context))
        return {}, {"route": route, "route_kind": "via"}

    response = handle(_request(), _hooks(execute_tool, calls))

    assert calls[0][0] == "weather"
    assert calls[1][0] == "plan_via_route"
    assert calls[1][1]["start"] == {"name": "南门", "type": "poi"}
    assert calls[1][1]["via_points"] == [{"name": "图书馆", "type": "poi"}]
    assert calls[1][1]["end"] == {"name": "北门", "type": "poi"}
    assert calls[1][1]["mode"] == "bike"
    assert calls[1][1]["constraints"] == {"avoid_steps": True}
    assert calls[1][2]["uid"] == "user-1"
    assert response["route"] is route
    assert response["route"]["timings_ms"] == {"previous": {"path_search": 12}, "agent": 0.0}
    assert response["message"] == "路线已生成路况已核对"
    assert response["weather"] == {"weather": "clear"}


def test_named_via_asks_for_start_before_calling_route_tool():
    calls = []
    response = handle(
        _request(named_via={"start": "", "via": ["图书馆"], "end": "北门"},
                 query="途经图书馆再到北门", original_request="途经图书馆再到北门"),
        _hooks(lambda *_args: calls.append("route"), calls),
    )

    assert response["response_kind"] == "clarify"
    assert "图书馆" in response["message"] and "北门" in response["message"]
    assert calls == []


def test_named_via_verification_failure_is_not_rewritten_as_place_clarification():
    calls = []

    def execute_tool(_name, _args, _context):
        return {"error": "route_verification_failed"}, None

    response = handle(_request(), _hooks(execute_tool, calls))

    assert response["error"] == "route_verification_failed"
    assert "未通过独立核验" in response["message"]
    assert response["weather"] == {"weather": "clear"}


def test_absent_named_via_does_not_intercept_other_requests():
    calls = []
    response = handle(_request(named_via=None), _hooks(lambda *_args: calls.append("route"), calls))
    assert response is None
    assert calls == []
