import copy
from types import SimpleNamespace

from agents.planner_tool_runtime import PlannerToolRuntime


class RecordingProvenance:
    def __init__(self):
        self.activities = []
        self.finished = []
        self.fail_finish = False

    def add_activity(self, tool_name, **details):
        self.activities.append((tool_name, details))

    def finish(self, **details):
        if self.fail_finish:
            raise RuntimeError("provenance unavailable")
        self.finished.append(details)
        return {"run_id": "run-1", **details}


def test_weather_snapshot_is_shared_inside_one_run_and_isolated_between_runs():
    calls = []

    def backend(name, args, context):
        calls.append((name, copy.deepcopy(context)))
        if name == "get_weather":
            context["_route_weather_snapshot"] = {"version": "weather-v1"}
        return {}, None

    runtime = PlannerToolRuntime(
        execute_backend=backend,
        provenance_recorder=RecordingProvenance(),
        context={"task_revision": 7},
        proof_identity={"task_id": "task-1"},
    )
    first_context = {"query": "查天气"}
    runtime.execute("get_weather", {}, first_context, record_trace=False)
    runtime.execute("plan_route", {}, {"query": "规划路线"}, record_trace=False)

    assert "_route_weather_snapshot" not in first_context
    assert calls[1][1]["_route_weather_snapshot"] == {"version": "weather-v1"}
    assert calls[1][1]["task_revision"] == 7
    assert calls[1][1]["_route_proof_identity"] == {"task_id": "task-1"}

    next_run = PlannerToolRuntime(
        execute_backend=backend,
        provenance_recorder=RecordingProvenance(),
        context={"task_revision": 8},
    )
    next_run.execute("plan_route", {}, {"query": "下一轮规划"}, record_trace=False)
    assert "_route_weather_snapshot" not in calls[-1][1]
    assert calls[-1][1]["task_revision"] == 8


def test_each_public_clue_source_attempt_reaches_later_tools_in_the_same_run():
    calls = []

    def backend(name, args, context):
        calls.append((name, copy.deepcopy(context)))
        if name == "collect_road_clues":
            source_id = {
                "web": "public_web_search",
                "whu_public_notice": "whu_public_notice_search",
            }[args["source"]]
            context["_route_scene_collection_attempts"] = ["east-road"]
            source_attempts = context.setdefault("_route_scene_collection_source_attempts", {})
            source_attempts.setdefault("east-road", []).append(source_id)
        return {}, None

    runtime = PlannerToolRuntime(
        execute_backend=backend,
        provenance_recorder=RecordingProvenance(),
    )
    runtime.execute(
        "collect_road_clues", {"source": "web"}, {"query": "查道路"}, record_trace=False
    )
    runtime.execute(
        "collect_road_clues", {"source": "whu_public_notice"},
        {"query": "查道路"}, record_trace=False,
    )
    runtime.execute("plan_route", {}, {"query": "规划路线"}, record_trace=False)

    assert calls[1][1]["_route_scene_collection_attempts"] == ["east-road"]
    assert calls[1][1]["_route_scene_collection_source_attempts"] == {
        "east-road": ["public_web_search"],
    }
    assert calls[2][1]["_route_scene_collection_source_attempts"] == {
        "east-road": ["public_web_search", "whu_public_notice_search"],
    }


def test_finish_response_attaches_run_provenance_and_calls_completion_hook():
    recorder = RecordingProvenance()
    runtime = PlannerToolRuntime(
        execute_backend=lambda *_: ({}, None),
        provenance_recorder=recorder,
    )
    response = {
        "response_kind": "route",
        "route": {"route_verification": {"status": "pass"}},
        "suggestions": [{"name": "食堂"}],
        "turns": 2,
    }
    completed = []

    result = runtime.finish_response(
        response,
        verification_getter=lambda item: item["route"]["route_verification"],
        on_finished=completed.append,
    )

    assert result is response
    assert response["provenance"]["run_id"] == "run-1"
    assert recorder.finished[0]["artifact_kinds"] == ["route", "suggestions"]
    assert recorder.finished[0]["verification_status"] == "pass"
    assert recorder.finished[0]["turns"] == 2
    assert completed == [response]


def test_finish_response_skips_non_dict_and_completion_hook():
    recorder = RecordingProvenance()
    runtime = PlannerToolRuntime(
        execute_backend=lambda *_: ({}, None),
        provenance_recorder=recorder,
    )
    completed = []

    result = runtime.finish_response(
        "plain response",
        verification_getter=lambda _: None,
        on_finished=completed.append,
    )

    assert result == "plain response"
    assert recorder.finished == []
    assert completed == []


def test_finish_response_calls_completion_hook_when_provenance_fails(caplog):
    recorder = RecordingProvenance()
    recorder.fail_finish = True
    runtime = PlannerToolRuntime(
        execute_backend=lambda *_: ({}, None),
        provenance_recorder=recorder,
    )
    response = {"response_kind": "chat"}
    completed = []

    result = runtime.finish_response(
        response,
        verification_getter=lambda _: None,
        on_finished=completed.append,
    )

    assert result is response
    assert "provenance" not in response
    assert completed == [response]
    assert "溯源记录封口失败" in caplog.text


def test_execute_model_call_preserves_map_origin_and_route_constraints():
    calls = []

    def backend(name, args, context):
        calls.append((name, args, context))
        return {"ok": True}, None

    runtime = PlannerToolRuntime(
        execute_backend=backend,
        provenance_recorder=RecordingProvenance(),
    )
    manual_start = {"type": "coord", "name": "地图起点", "lng": 1, "lat": 2}
    result, _, args, active_weights, avoid_slope = runtime.execute_model_call(
        "plan_route",
        '{"end":{"name":"图书馆"},"weights":{"distance":0.6},"constraints":{"avoid_steps":false}}',
        route_tools={"plan_route"},
        tool_query="赶时间，避开台阶",
        uid="user-1",
        manual_start=manual_start,
        manual_start_applies=True,
        asks_for_origin=lambda _: False,
        allow_preferences=True,
        active_weights=None,
        avoid_slope=True,
        avoid_steps=True,
    )

    assert result == {"ok": True}
    assert args["start"] == manual_start
    assert args["constraints"] == {"avoid_steps": True, "slope": "avoid"}
    assert active_weights == {"distance": 0.6}
    assert avoid_slope is True
    assert calls[0][2] == {"query": "赶时间，避开台阶", "uid": "user-1"}


def test_execute_model_call_rejects_invalid_json_without_calling_backend():
    calls = []
    recorder = RecordingProvenance()
    runtime = PlannerToolRuntime(
        execute_backend=lambda *args: calls.append(args),
        provenance_recorder=recorder,
    )

    result, artifact, args, _, _ = runtime.execute_model_call(
        "plan_route",
        "{broken",
        route_tools={"plan_route"},
        tool_query="路线请求",
        uid=None,
        manual_start=None,
        manual_start_applies=False,
        asks_for_origin=lambda _: False,
        allow_preferences=False,
        active_weights=None,
        avoid_slope=False,
        avoid_steps=False,
    )

    assert result["error"] == "invalid_args"
    assert artifact is None
    assert args == {}
    assert calls == []
    assert recorder.activities[-1][1]["outcome"] == "invalid_args"


def test_execute_model_call_replaces_origin_question_when_map_start_is_selected():
    calls = []
    runtime = PlannerToolRuntime(
        execute_backend=lambda *args: calls.append(args),
        provenance_recorder=RecordingProvenance(),
    )
    result, artifact, args, _, _ = runtime.execute_model_call(
        "ask_user",
        '{"question":"请问你的起点在哪里？"}',
        route_tools={"plan_route"},
        tool_query="去图书馆",
        uid=None,
        manual_start={"type": "coord", "name": "地图起点"},
        manual_start_applies=True,
        asks_for_origin=lambda question: "起点" in question,
        allow_preferences=False,
        active_weights=None,
        avoid_slope=False,
        avoid_steps=False,
    )

    assert "地图上手动选定起点" in result["message"]
    assert artifact is None
    assert args["question"] == "请问你的起点在哪里？"
    assert calls == []


def test_append_skipped_tool_results_completes_protocol_and_traces_each_tool():
    recorder = RecordingProvenance()
    runtime = PlannerToolRuntime(
        execute_backend=lambda *_: ({}, None),
        provenance_recorder=recorder,
    )
    messages = []
    tool_calls = [
        SimpleNamespace(id="call-1", function=SimpleNamespace(name="plan_route")),
        SimpleNamespace(id="call-2", function=SimpleNamespace(name="get_weather")),
    ]

    runtime.append_skipped_tool_results(
        messages,
        tool_calls,
        error_code="not_executed_after_route_verification_failure",
        message="前一条路线未通过核验，后续调用未执行。",
        trace_outcome="skipped_after_route_verification_failure",
        serialize_result=lambda result: result["error"],
    )

    assert [item["tool_call_id"] for item in messages] == ["call-1", "call-2"]
    assert all(item["content"] == "not_executed_after_route_verification_failure"
               for item in messages)
    assert [item[0] for item in recorder.activities] == ["plan_route", "get_weather"]
    assert all(item[1]["outcome"] == "skipped_after_route_verification_failure"
               for item in recorder.activities)
