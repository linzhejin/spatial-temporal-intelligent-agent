from types import SimpleNamespace

from agents import place_route_retry_flow


def _hooks(*, route=None, error=None, pois=None, with_next=None):
    calls = []

    def replan(legs, context):
        calls.append((legs, context))
        return route, error

    hooks = place_route_retry_flow.PlaceRouteRetryHooks(
        tools=SimpleNamespace(load_pois=lambda: pois or []),
        replan_changed=replan,
        build_route_message=lambda _: "路线已更新。",
        place_replan_notice=lambda reason: f"通知:{reason}",
        with_next_place_stage=with_next or (lambda response, *_: response),
    )
    return hooks, calls


def test_handle_ignores_non_retry_requests():
    hooks, calls = _hooks()

    response = place_route_retry_flow.handle(
        place_route_retry_flow.PlaceRouteRetryRequest(
            query="改成骑行", place_request={"pending_slot": "route_retry"},
        ),
        hooks,
    )

    assert response is None
    assert calls == []


def test_failed_retry_keeps_the_saved_task_and_offers_retry():
    legs = [{"route_id": "old-route"}]
    pending = {
        "pending_slot": "route_retry",
        "completed_legs": legs,
        "original_query": "从A到B再到C",
        "constraints": {"avoid_steps": True},
        "confirmed_strategy_override": "flat",
        "root_query": "从A到B再到C",
        "follow_up_requests": [{"query": "到C"}],
    }
    hooks, calls = _hooks(error="路况再次变化")

    response = place_route_retry_flow.handle(
        place_route_retry_flow.PlaceRouteRetryRequest(query="重试", place_request=pending),
        hooks,
    )

    assert calls == [(legs, {
        "query": "从A到B再到C",
        "uid": None,
        "task_constraints": {"avoid_steps": True},
        "confirmed_strategy_override": "flat",
        "task_root_query": "从A到B再到C",
        "follow_up_requests": [{"query": "到C"}],
    })]
    assert response["response_kind"] == "clarify"
    assert response["message"] == "路况再次变化"
    assert response["clarify"]["options"] == ["重试"]
    assert response["place_request"] is pending


def test_successful_retry_resumes_follow_up_from_the_new_destination():
    route = {"route_state": {"end": {"poi_id": "poi_b"}}}
    destination = {"id": "poi_b", "name": "B"}
    pending = {
        "pending_slot": "route_retry",
        "completed_legs": [{"route_id": "old-route"}],
        "original_query": "从A到B再到C",
        "follow_up_requests": [{"query": "到C"}],
    }
    next_stage_calls = []

    def with_next(response, poi, resumed, followups):
        next_stage_calls.append((response, poi, resumed, followups))
        return {**response, "continued": True}

    hooks, _ = _hooks(route=route, pois=[destination], with_next=with_next)
    response = place_route_retry_flow.handle(
        place_route_retry_flow.PlaceRouteRetryRequest(query="重试", place_request=pending),
        hooks,
    )

    assert response["continued"] is True
    assert next_stage_calls[0][0]["route"] is route
    assert next_stage_calls[0][1] == destination
    assert next_stage_calls[0][2]["completed_legs"] == []
    assert next_stage_calls[0][2]["pending_slot"] is None
    assert next_stage_calls[0][3] == pending["follow_up_requests"]


def test_successful_retry_requires_destination_when_followups_remain():
    pending = {
        "pending_slot": "route_retry",
        "completed_legs": [],
        "follow_up_requests": [{"query": "到C"}],
    }
    hooks, _ = _hooks(route={"route_state": {"end": {"poi_id": "missing"}}})

    response = place_route_retry_flow.handle(
        place_route_retry_flow.PlaceRouteRetryRequest(query="重新规划", place_request=pending),
        hooks,
    )

    assert response["response_kind"] == "clarify"
    assert response["route"] is None
    assert "后续目标可靠关联" in response["message"]
