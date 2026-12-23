from types import SimpleNamespace

from agents import place_selection_flow


def _hooks(*, tools=None, execute_tool=None, explicit_start=None, coordinate_start=None,
           with_next=None):
    return place_selection_flow.PlaceSelectionHooks(
        tools=tools or SimpleNamespace(load_pois=lambda: []),
        explicit_place_start=explicit_start or (lambda _: None),
        current_coordinate_start=coordinate_start or (lambda: None),
        place_request_state=lambda query, **values: {"query": query, **values},
        tool_constraints=lambda constraints: constraints,
        explicit_strategy=lambda _: None,
        execute_tool=execute_tool or (lambda *_: ({"message": "no route"}, None)),
        normalize_timings=lambda timings, **_: timings or {},
        build_route_message=lambda _: "路线已生成。",
        road_condition_feedback=lambda *_: "",
        with_next_place_stage=with_next or (lambda response, *_: response),
    )


def test_handle_without_selection_does_not_claim_the_request():
    request = place_selection_flow.PlaceSelectionRequest(
        query="推荐食堂", place_request=None, selected_poi_id=None,
        travel_mode="walk", uid=None,
    )

    assert place_selection_flow.handle(request, _hooks()) is None


def test_handle_rejects_selection_outside_saved_candidate_list():
    execute_calls = []
    request = place_selection_flow.PlaceSelectionRequest(
        query="选这个", place_request={"candidate_poi_ids": ["poi_001"]},
        selected_poi_id="poi_002", travel_mode="walk", uid="user-1",
    )

    response = place_selection_flow.handle(
        request,
        _hooks(execute_tool=lambda *args: execute_calls.append(args)),
    )

    assert response["response_kind"] == "chat"
    assert "不属于当前列表" in response["message"]
    assert execute_calls == []


def test_handle_asks_for_start_before_planning_selected_place():
    tools = SimpleNamespace(load_pois=lambda: [{"id": "poi_001", "name": "桂园食堂"}])
    request = place_selection_flow.PlaceSelectionRequest(
        query="桂园食堂", place_request={"candidate_poi_ids": ["poi_001"]},
        selected_poi_id="poi_001", travel_mode="walk", uid=None,
    )
    execute_calls = []

    response = place_selection_flow.handle(
        request,
        _hooks(tools=tools, execute_tool=lambda *args: execute_calls.append(args)),
    )

    assert response["response_kind"] == "clarify"
    assert "从哪里出发" in response["message"]
    assert response["place_request"]["selected_poi_id"] == "poi_001"
    assert execute_calls == []


def test_handle_restores_saved_route_conditions_and_follow_up_stage():
    tools = SimpleNamespace(load_pois=lambda: [{"id": "poi_001", "name": "桂园食堂"}])
    saved = {
        "pending_slot": "selection",
        "candidate_poi_ids": ["poi_001"],
        "start": {"type": "poi", "name": "桂园六舍"},
        "mode": "bike",
        "constraints": {"avoid_steps": True, "avoid_slope": True},
        "strategy": "flat",
        "original_query": "从桂园六舍出发，避开台阶和陡坡找食堂",
        "follow_up_requests": [{"query": "超市", "activities": ["convenience_store"]}],
    }
    calls = []
    followups = []
    route = {"timings_ms": {}}

    def execute_tool(name, args, context):
        calls.append((name, args, context))
        return {"ok": True}, {"route": route}

    def with_next(response, destination, request, pending_followups):
        followups.append((destination, request, pending_followups))
        return response

    response = place_selection_flow.handle(
        place_selection_flow.PlaceSelectionRequest(
            query="桂园食堂", place_request=saved, selected_poi_id="poi_001",
            travel_mode="walk", uid="user-1",
        ),
        _hooks(tools=tools, execute_tool=execute_tool, with_next=with_next),
    )

    assert calls[0][0] == "plan_route"
    assert calls[0][1]["start"] == saved["start"]
    assert calls[0][1]["mode"] == "bike"
    assert calls[0][1]["constraints"] == saved["constraints"]
    assert calls[0][1]["strategy"] == "flat"
    assert calls[0][2]["uid"] == "user-1"
    assert "避开台阶和陡坡找食堂 桂园食堂" in calls[0][2]["query"]
    assert response["response_kind"] == "route"
    assert response["suggestions"][0]["label"] == "继续下一步"
    assert followups[0][0]["id"] == "poi_001"
    assert followups[0][2] == saved["follow_up_requests"]
