from agents.decision_relevant_source_scheduler import (
    choose_adaptive_source_policy,
    choose_decision_relevant_source,
)


def _scenarios():
    return [
        {
            "scenario_id": "closed_active",
            "facts": {"state": "closed", "validity": "active"},
            "route_costs_m": {"direct": None, "detour": 2320.6},
        },
        {
            "scenario_id": "open_active",
            "facts": {"state": "open", "validity": "active"},
            "route_costs_m": {"direct": 1999.3, "detour": 2320.6},
        },
        {
            "scenario_id": "closed_expired",
            "facts": {"state": "closed", "validity": "expired"},
            "route_costs_m": {"direct": 1999.3, "detour": 2320.6},
        },
    ]


def _candidate(source_id, fields, latency, answers):
    return {"source_id": source_id, "fields": fields, "max_latency_s": latency,
            "answers_by_scenario": answers}


def test_single_source_is_not_scheduled_when_no_single_query_reduces_regret():
    result = choose_decision_relevant_source(
        scenarios=_scenarios(), candidates=[
            _candidate("notice", ["validity"], 5, {
                "closed_active": {"validity": "active"},
                "open_active": {"validity": "active"},
                "closed_expired": {"validity": "expired"},
            }),
            _candidate("field_review", ["state"], 12, {
                "closed_active": {"state": "closed"},
                "open_active": {"state": "open"},
                "closed_expired": {"state": "closed"},
            }),
        ], mode="walk", remaining_time_s=20, attempted_lineage_ids=set(),
    )
    assert result["status"] == "retain_contingency"
    assert result["reason"] == "no_eligible_source_reduces_worst_case_route_regret_before_deadline"
    assert result["baseline"]["worst_case_route_regret_m"] == 321.3


def test_deadline_exclusion_and_no_regret_reduction_returns_contingency():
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
    assert result["reason"] == "no_eligible_source_reduces_worst_case_route_regret_before_deadline"
    assert result["baseline"]["worst_case_route_regret_m"] == 321.3
    assert result["probability_model_used"] is False
    assert result["excluded_candidates"] == [
        {"source_id": "late", "reason": "latency_exceeds_remaining_time"},
        {"source_id": "weather", "reason": "no_route_regret_reduction"},
    ]


def test_filters_duplicate_lineage_and_inapplicable_mode():
    answers = {
        "closed_active": {"state": "closed", "validity": "active"},
        "open_active": {"state": "open", "validity": "active"},
        "closed_expired": {"state": "closed", "validity": "expired"},
    }
    result = choose_decision_relevant_source(
        scenarios=_scenarios(), candidates=[
            {**_candidate("repeat", ["state", "validity"], 2, answers), "lineage_id": "seen"},
            {**_candidate("drive_only", ["state", "validity"], 2, answers), "modes": ["drive"]},
        ], mode="walk", remaining_time_s=10, attempted_lineage_ids={"seen"},
    )
    assert result["status"] == "retain_contingency"
    assert {item["reason"] for item in result["excluded_candidates"]} == {
        "source_lineage_already_attempted", "mode_not_supported",
    }


def test_requires_a_feasible_backup_route_across_all_unresolved_scenarios():
    try:
        choose_decision_relevant_source(
            scenarios=[
                {"scenario_id": "a", "facts": {}, "route_costs_m": {"north": 10, "south": None}},
                {"scenario_id": "b", "facts": {}, "route_costs_m": {"north": None, "south": 12}},
            ], candidates=[], mode="walk", remaining_time_s=2,
        )
    except ValueError as error:
        assert "share at least one feasible route" in str(error)
    else:
        raise AssertionError("the finite scenario set must include a safe common fallback")


def test_adaptive_policy_uses_notice_then_field_review_when_both_are_needed():
    candidates = [
        _candidate("notice", ["validity"], 5, {
            "closed_active": {"validity": "active"},
            "open_active": {"validity": "active"},
            "closed_expired": {"validity": "expired"},
        }),
        _candidate("field_review", ["state"], 12, {
            "closed_active": {"state": "closed"},
            "open_active": {"state": "open"},
            "closed_expired": {"state": "closed"},
        }),
        _candidate("image_candidate", ["visual_candidate"], 4, {
            scenario_id: {"visual_candidate": "work_material_candidate"}
            for scenario_id in ("closed_active", "open_active", "closed_expired")
        }),
    ]

    policy = choose_adaptive_source_policy(
        scenarios=_scenarios(), candidates=candidates, mode="walk",
        remaining_time_s=20,
    )

    assert policy["action"] == "query_source"
    assert policy["source_id"] == "notice"
    assert policy["worst_case_route_regret_m"] == 0
    assert policy["worst_case_elapsed_s"] == 17
    expired = next(
        branch for branch in policy["branches"]
        if branch["answer"]["validity"] == "expired"
    )
    active = next(
        branch for branch in policy["branches"]
        if branch["answer"]["validity"] == "active"
    )
    assert expired["answer"]["validity"] == "expired"
    assert expired["policy"]["action"] == "execute_contingency"
    assert active["answer"]["validity"] == "active"
    assert active["policy"]["source_id"] == "field_review"


def test_adaptive_policy_does_not_start_a_query_that_cannot_finish_the_plan():
    notice = _candidate("notice", ["validity"], 5, {
        "closed_active": {"validity": "active"},
        "open_active": {"validity": "active"},
        "closed_expired": {"validity": "expired"},
    })
    field_review = _candidate("field_review", ["state"], 12, {
        "closed_active": {"state": "closed"},
        "open_active": {"state": "open"},
        "closed_expired": {"state": "closed"},
    })
    result = choose_adaptive_source_policy(
        scenarios=_scenarios(), candidates=[notice, field_review], mode="walk",
        remaining_time_s=16,
    )

    assert result["action"] == "execute_contingency"
    assert result["worst_case_route_regret_m"] == 321.3
    assert result["worst_case_elapsed_s"] == 0


def test_adaptive_policy_does_not_query_two_adapters_for_the_same_lineage():
    notice = _candidate("notice", ["validity"], 5, {
        "closed_active": {"validity": "active"},
        "open_active": {"validity": "active"},
        "closed_expired": {"validity": "expired"},
    })
    repost = _candidate("notice_repost", ["validity"], 3, {
        "closed_active": {"validity": "active"},
        "open_active": {"validity": "active"},
        "closed_expired": {"validity": "expired"},
    })
    field_review = _candidate("field_review", ["state"], 12, {
        "closed_active": {"state": "closed"},
        "open_active": {"state": "open"},
        "closed_expired": {"state": "closed"},
    })
    candidates = [
        {**notice, "lineage_id": "notice-document"},
        {**repost, "lineage_id": "notice-document"},
        {**field_review, "lineage_id": "field-review"},
    ]

    result = choose_adaptive_source_policy(
        scenarios=_scenarios(), candidates=candidates, mode="walk",
        remaining_time_s=20,
    )
    active = next(
        branch for branch in result["branches"]
        if branch["answer"]["validity"] == "active"
    )

    assert result["source_id"] in {"notice", "notice_repost"}
    assert active["policy"]["source_id"] == "field_review"
    assert all(
        branch["policy"].get("source_id") != "notice_repost"
        for branch in result["branches"]
    )
