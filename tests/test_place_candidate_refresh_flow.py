from agents import result_maintenance
from agents.place_candidate_refresh_flow import (
    PlaceCandidateRefreshHooks,
    PlaceCandidateRefreshRequest,
    refresh_stale_candidates,
)


def _request(**overrides):
    values = {
        "query": "去附近餐厅",
        "uid": "user-1",
        "place_request": {
            "pending_slot": "selection",
            "search_anchor": {"type": "poi", "name": "图书馆"},
            "start": {"type": "poi", "name": "图书馆"},
            "activities": ["meal"],
            "subcategories": [],
            "constraints": {"slope": "avoid"},
            "completed_legs": [],
            "result_dependencies": {"version": "old"},
            "original_query": "从图书馆附近找餐厅",
        },
        "selected_poi_id": "meal-1",
        "fresh_named_choice": False,
    }
    values.update(overrides)
    return PlaceCandidateRefreshRequest(**values)


def _hooks(execute_tool, *, constraints=None):
    return PlaceCandidateRefreshHooks(
        place_candidate_constraints=constraints or (lambda *_args, **_kwargs: {"slope": "avoid"}),
        place_candidate_radius_m=lambda query, categories: 900,
        place_candidate_limit=lambda query, activities, *, catalog: 5,
        candidate_snapshot_rows=lambda candidates: [
            {"poi_id": item["poi_id"], "name": item["name"]} for item in candidates
        ],
        execute_tool=execute_tool,
    )


def test_current_snapshot_keeps_existing_selection_flow(monkeypatch):
    monkeypatch.setattr(result_maintenance, "candidate_snapshot_is_current", lambda _deps: True)
    response = refresh_stale_candidates(_request(), _hooks(lambda *_args: None))
    assert response is None


def test_fresh_named_choice_does_not_trigger_stale_snapshot_refresh(monkeypatch):
    monkeypatch.setattr(result_maintenance, "candidate_snapshot_is_current", lambda _deps: False)
    response = refresh_stale_candidates(
        _request(fresh_named_choice=True), _hooks(lambda *_args: None),
    )
    assert response is None


def test_stale_snapshot_refreshes_candidates_and_updates_saved_request(monkeypatch):
    checks = iter([False, True])
    monkeypatch.setattr(
        result_maintenance, "candidate_snapshot_is_current", lambda _deps: next(checks),
    )

    def record_snapshot(pending, _result):
        pending["result_dependencies"] = {"version": "new"}

    monkeypatch.setattr(result_maintenance, "record_candidate_snapshot", record_snapshot)
    calls = []

    def execute_tool(name, args, context):
        calls.append((name, args, context))
        candidate = {"poi_id": "meal-2", "name": "新候选餐厅"}
        return {"ok": True}, {"candidates": [candidate]}

    response = refresh_stale_candidates(_request(), _hooks(execute_tool))

    assert calls[0][0] == "search_poi_candidates"
    assert calls[0][1]["start"]["name"] == "图书馆"
    assert calls[0][1]["activities"] == ["meal"]
    assert calls[0][1]["max_distance_m"] == 900
    assert calls[0][1]["limit"] == 5
    assert calls[0][1]["constraints"] == {"slope": "avoid"}
    assert calls[0][2] == {"query": "从图书馆附近找餐厅", "uid": "user-1"}
    assert response["response_kind"] == "candidates"
    assert response["place_request"]["candidate_poi_ids"] == ["meal-2"]
    assert response["place_request"]["candidate_places"] == [
        {"poi_id": "meal-2", "name": "新候选餐厅"},
    ]
    assert response["candidates"][0]["place_id"] == "meal-2"
    assert response["candidates"][0]["recommendation_start_name"] == "图书馆"


def test_unavailable_refresh_returns_retry_clarification(monkeypatch):
    checks = iter([False, False])
    monkeypatch.setattr(
        result_maintenance, "candidate_snapshot_is_current", lambda _deps: next(checks),
    )
    monkeypatch.setattr(result_maintenance, "record_candidate_snapshot", lambda *_args: None)
    response = refresh_stale_candidates(
        _request(),
        _hooks(lambda *_args: ({"error": "source unavailable"}, {"candidates": []})),
    )
    assert response["response_kind"] == "clarify"
    assert response["clarify"]["options"] == ["重新查询"]
    assert response["place_request"]["pending_slot"] == "follow_up"


def test_invalid_saved_request_is_cleared_without_search(monkeypatch):
    monkeypatch.setattr(result_maintenance, "candidate_snapshot_is_current", lambda _deps: False)
    called = []
    response = refresh_stale_candidates(
        _request(place_request={
            "pending_slot": "selection",
            "search_anchor": {},
            "activities": ["meal"],
        }),
        _hooks(lambda *_args: called.append(True)),
    )
    assert response["response_kind"] == "clarify"
    assert "起点无法确认" in response["message"]
    assert called == []
