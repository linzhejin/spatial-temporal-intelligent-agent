from agents.place_request_goal_review import (
    PlaceRequestGoalReviewHooks,
    review_pending_place_goal,
)


def _hooks(*, corrected=None, selected="poi-1"):
    def apply_correction(saved, _query):
        return corrected if corrected is not None else saved

    def selected_candidate(_query, candidate_ids, _candidate_places):
        return selected if selected in candidate_ids else None

    return PlaceRequestGoalReviewHooks(
        apply_place_request_correction=apply_correction,
        selected_candidate_from_text=selected_candidate,
    )


def _pending(**overrides):
    values = {
        "pending_slot": "selection",
        "completed_legs": [{"route_state": {"route_kind": "direct"}}],
        "candidate_poi_ids": ["poi-1", "poi-2"],
        "candidate_places": [{"poi_id": "poi-1", "name": "候选地点"}],
        "constraints": {},
        "root_query": "先去图书馆，再找餐厅",
    }
    values.update(overrides)
    return values


def test_explicit_global_goal_is_returned_for_the_next_selection_stage():
    review = review_pending_place_goal(
        "全程风景优先",
        _pending(),
        None,
        _hooks(),
    )

    assert review.confirmed_goal == "scenery"
    assert review.response is None
    assert review.place_request["pending_slot"] == "selection"


def test_unscoped_slope_change_keeps_selected_candidate_and_requires_review():
    review = review_pending_place_goal(
        "少爬坡",
        _pending(),
        None,
        _hooks(),
    )

    assert review.response["response_kind"] == "clarify"
    assert review.place_request["selected_poi_id"] == "poi-1"
    assert review.place_request["unresolved_route_requirements"] == "少爬坡"


def test_changed_hard_constraints_cannot_be_applied_to_the_saved_prefix():
    saved = _pending()
    review = review_pending_place_goal(
        "全程风景优先",
        saved,
        "poi-2",
        _hooks(corrected={"constraints": {"avoid_steps": True}}),
    )

    assert review.response["response_kind"] == "clarify"
    assert review.place_request["selected_poi_id"] == "poi-2"
    assert review.place_request["unresolved_route_requirements"] == "全程风景优先"
    assert saved.get("unresolved_route_requirements") is None


def test_unresolved_saved_requirement_is_not_cleared_by_a_new_global_goal():
    review = review_pending_place_goal(
        "全程风景优先",
        _pending(unresolved_route_requirements="避坡范围未确认"),
        "poi-1",
        _hooks(),
    )

    assert review.confirmed_goal == "scenery"
    assert review.response["response_kind"] == "clarify"
    assert review.place_request["strategy"] == "scenery"
    assert review.place_request["confirmed_strategy_override"] == "scenery"
    assert review.place_request["unresolved_route_requirements"] == "避坡范围未确认"
