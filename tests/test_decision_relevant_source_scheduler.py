from agents.decision_relevant_source_scheduler import choose_decision_relevant_source


def _scenarios():
    return [
        {"scenario_id": "closed_active", "facts": {"state": "closed", "validity": "active"}, "route_id": "detour", "reachable": True, "route_cost_m": 2320.6},
        {"scenario_id": "open_active", "facts": {"state": "open", "validity": "active"}, "route_id": "direct", "reachable": True, "route_cost_m": 1999.3},
        {"scenario_id": "closed_expired", "facts": {"state": "closed", "validity": "expired"}, "route_id": "direct", "reachable": True, "route_cost_m": 1999.3},
    ]


def _candidate(source_id, fields, latency, answers):
    return {"source_id": source_id, "fields": fields, "max_latency_s": latency,
            "answers_by_scenario": answers}


def test_selects_source_that_reduces_route_ambiguity_not_most_fact_fields():
    result = choose_decision_relevant_source(
        scenarios=_scenarios(), candidates=[
            _candidate("notice", ["validity", "notice_text", "publisher"], 5, {
                "closed_active": {"validity": "active", "notice_text": "road work", "publisher": "campus"},
                "open_active": {"validity": "active", "notice_text": "road work", "publisher": "campus"},
                "closed_expired": {"validity": "expired", "notice_text": "road work", "publisher": "campus"},
            }),
            _candidate("field_review", ["state", "validity"], 12, {
                "closed_active": {"state": "closed", "validity": "active"},
                "open_active": {"state": "open", "validity": "active"},
                "closed_expired": {"state": "closed", "validity": "expired"},
            }),
        ], mode="walk", remaining_time_s=20, attempted_lineage_ids=set(),
    )
    assert result["status"] == "scheduled"
    assert result["source_id"] == "field_review"
    assert result["baseline_ambiguity"]["distinct_route_count"] == 2
    assert result["worst_case_remaining_ambiguity"]["distinct_route_count"] == 1


def test_deadline_exclusion_and_no_reduction_returns_contingency():
    result = choose_decision_relevant_source(
        scenarios=_scenarios(), candidates=[
            _candidate("late", ["state", "validity"], 30, {
                "closed_active": {"state": "closed", "validity": "active"},
                "open_active": {"state": "open", "validity": "active"},
                "closed_expired": {"state": "closed", "validity": "expired"},
            }),
            _candidate("weather", ["weather"], 2, {
                "closed_active": {"weather": "dry"}, "open_active": {"weather": "dry"},
                "closed_expired": {"weather": "dry"},
            }),
        ], mode="walk", remaining_time_s=10, attempted_lineage_ids=set(),
    )
    assert result["status"] == "retain_contingency"
    assert result["reason"] == "no_eligible_source_reduces_route_ambiguity_before_deadline"
    assert result["probability_model_used"] is False
    assert result["excluded_candidates"] == [
        {"source_id": "late", "reason": "latency_exceeds_remaining_time"},
        {"source_id": "weather", "reason": "no_route_decision_reduction"},
    ]


def test_filters_duplicate_lineage_and_inapplicable_mode():
    result = choose_decision_relevant_source(
        scenarios=_scenarios(), candidates=[
            {**_candidate("repeat", ["state", "validity"], 2, {
                "closed_active": {"state": "closed", "validity": "active"},
                "open_active": {"state": "open", "validity": "active"},
                "closed_expired": {"state": "closed", "validity": "expired"},
            }), "lineage_id": "seen"},
            {**_candidate("drive_only", ["state", "validity"], 2, {
                "closed_active": {"state": "closed", "validity": "active"},
                "open_active": {"state": "open", "validity": "active"},
                "closed_expired": {"state": "closed", "validity": "expired"},
            }), "modes": ["drive"]},
        ], mode="walk", remaining_time_s=10, attempted_lineage_ids={"seen"},
    )
    assert result["status"] == "retain_contingency"
    assert {item["reason"] for item in result["excluded_candidates"]} == {
        "source_lineage_already_attempted", "mode_not_supported",
    }
