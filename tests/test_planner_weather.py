from agents.planner_weather import add_route_weather, fetch_requested_weather


def test_weather_lookup_runs_only_for_explicit_weather_request():
    calls = []

    def execute_tool(name, args, context):
        calls.append((name, args, context))
        return {"weather": "晴", "temperature": 18}, None

    assert fetch_requested_weather("去图书馆", uid="user-1", execute_tool=execute_tool) is None
    assert fetch_requested_weather("去图书馆，不用查天气", uid="user-1",
                                   execute_tool=execute_tool) is None
    result = fetch_requested_weather("去图书馆，顺便查天气", uid="user-1",
                                     execute_tool=execute_tool)

    assert result == {"weather": "晴", "temperature": 18}
    assert calls == [("get_weather", {}, {"query": "去图书馆，顺便查天气", "uid": "user-1"})]


def test_non_dictionary_weather_result_uses_unavailable_marker():
    result = fetch_requested_weather(
        "查天气", uid=None, execute_tool=lambda *_args: (None, None),
    )

    assert result == {"error": "weather_unavailable"}


def test_weather_result_is_added_to_route_and_clarification():
    response = {
        "response_kind": "clarify",
        "message": "还需要确认路线起点。",
        "clarify": {"question": "还需要确认路线起点。"},
    }
    weather = {"weather": "晴", "temperature": 18}

    result = add_route_weather(response, weather)

    assert result is response
    assert response["message"].endswith("天气参考：晴、18°C。")
    assert response["clarify"]["question"] == response["message"]
    assert response["weather"] == weather


def test_weather_failure_adds_unavailable_text_without_weather_payload():
    response = {"response_kind": "chat", "message": "路线可按最短距离规划。"}

    result = add_route_weather(response, {"error": "weather_unavailable"})

    assert result["message"].endswith("天气暂时获取不到。")
    assert "weather" not in result


def test_missing_weather_leaves_response_unchanged():
    response = {"response_kind": "chat", "message": "路线可按最短距离规划。"}

    assert add_route_weather(response, None) is response
    assert response == {"response_kind": "chat", "message": "路线可按最短距离规划。"}
