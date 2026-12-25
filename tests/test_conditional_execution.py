import pytest

from agents import conditional_execution


def _route(edges, duration_min):
    return {
        "mode": "walk",
        "duration_min": duration_min,
        "distance_m": duration_min * 100,
        "recommended_edge_ids": edges,
        "route_state": {
            "start": {"name": "A"}, "end": {"name": "B"},
            "strategy": {"name": "shortest"},
        },
        "route_verification": {"status": "pass"},
    }


def _prepared():
    base = {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk",
            "constraints": {}}
    return [
        ("确认开放", "verified_open", {**base, "constraints": {"excluded_edge_ids": []}}),
        ("确认封闭", "verified_closed", {
            **base, "constraints": {"excluded_edge_ids": [[2, 3, 0]]},
        }),
        ("未知或超时", "unknown", {
            **base, "constraints": {"excluded_edge_ids": [[2, 3, 0]]},
        }),
    ]


def _policy_for_routes(evaluated, *, verification_budget=1, prefix_duration_s=60):
    departure = 1_900_000_000.0
    return conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={
            "确认开放": prefix_duration_s,
            "确认封闭": prefix_duration_s,
            "未知或超时": prefix_duration_s,
        },
        prefix_distance_m=40 if prefix_duration_s else 0,
        verification_budget=verification_budget,
    )


def test_fallback_excludes_uncertain_edges_and_other_route_semantics_are_fixed():
    prepared = _prepared()
    base = {"start": {"name": "A"}, "end": {"name": "B"}, "mode": "walk",
            "constraints": {}}

    conditional_execution.validate_scenario_contract(base, prepared, "未知或超时")

    broken = list(prepared)
    broken[-1] = ("未知或超时", "unknown", {
        **base, "constraints": {"excluded_edge_ids": []},
    })
    with pytest.raises(conditional_execution.ConditionalPolicyError, match="保底情景"):
        conditional_execution.validate_scenario_contract(base, broken, "未知或超时")


def test_policy_moves_on_shared_prefix_and_uses_fallback_when_observation_is_unknown():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0], [3, 4, 0]], 3)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0], [5, 4, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 5, 0], [5, 4, 0]], 5)},
    ]
    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？",
        prepared=_prepared(),
        evaluated=evaluated,
        fallback_label="未知或超时",
        departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 120, "确认封闭": 150, "未知或超时": 140},
        prefix_distance_m=90,
    )

    assert policy["status"] == "ready"
    assert policy["method"] == "shared_prefix_observation_with_deadline_fallback"
    assert policy["shared_prefix_edge_ids"] == [[1, 2, 0]]
    assert policy["shared_prefix_distance_m"] == 90
    assert policy["observation_cutoff_after_start_s"] == 120
    assert policy["observation_cutoff_epoch"] == departure + 120
    schedule = policy["verification_schedule"]
    assert schedule["status"] == "scheduled"
    assert schedule["reason"] == "positive_finite_scenario_worst_case_fallback_gap"
    assert schedule["decision_sensitive"] is True
    assert schedule["query_budget"] == 1
    assert schedule["query_kind"] == "manual_user_observation"
    assert schedule["source_tool_calls"] == 0
    assert schedule["blocking"] is False
    assert schedule["response_deadline_epoch"] == departure + 120
    assert schedule["available_response_window_s"] == 120
    assert schedule["response_latency_assumption"] == "none; absent_or_late_result_uses_fallback"
    assert schedule["route_cost_comparison"]["scenario_fallback_gaps_m"]["verified_open"] == 200
    assert schedule["route_cost_comparison"]["worst_case_fallback_gap_m"] == 200
    assert schedule["route_cost_comparison"]["rule_name"] == (
        "finite_scenario_worst_case_fallback_gap_v2"
    )
    unknown = next(item for item in policy["branches"] if item["label"] == "未知或超时")
    assert unknown["action"] == "follow_fallback"
    assert unknown["route_label"] == "未知或超时"
    assert policy["late_or_invalid_observation"] == "follow_fallback"
    assert "no branch uses an unreceived result" in policy["non_anticipativity"]


def test_scheduler_skips_observation_when_open_and_closed_choose_same_route():
    departure = 1_900_000_000.0
    same_route = _route([[1, 2, 0], [2, 3, 0]], 4)
    evaluated = [
        {"label": "确认开放", "route": same_route},
        {"label": "确认封闭", "route": same_route},
        {"label": "未知或超时", "route": same_route},
    ]

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        prefix_distance_m=40,
    )

    assert policy["verification_schedule"]["status"] == "not_needed"
    assert policy["verification_schedule"]["reason"] == "same_route_for_all_outcomes"
    assert policy["verification_schedule"]["query_budget"] == 0


def test_scheduler_requires_predeparture_observation_when_routes_diverge_at_start():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 4)},
        {"label": "确认封闭", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
    ]

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 0, "确认封闭": 0, "未知或超时": 0},
        prefix_distance_m=0,
    )

    assert policy["verification_schedule"]["status"] == "predeparture_only"
    assert policy["verification_schedule"]["blocking"] is False
    assert policy["verification_schedule"]["query_budget"] == 1


def test_scheduler_does_not_spend_budget_on_different_but_equivalent_detours():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0], [3, 4, 0]], 5)},
        {"label": "确认封闭", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
    ]

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 0, "确认封闭": 0, "未知或超时": 0},
        prefix_distance_m=0,
    )

    schedule = policy["verification_schedule"]
    assert schedule["status"] == "not_needed"
    assert schedule["reason"] == "no_positive_finite_scenario_fallback_gap"
    assert schedule["decision_sensitive"] is False
    assert schedule["query_budget"] == 0
    assert schedule["route_cost_comparison"]["candidate_edge_validity_changes"] is True


def test_missing_cost_metrics_do_not_claim_no_value_when_routes_diverge_at_start():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 4, 0], [4, 3, 0]], 5)},
        {"label": "确认封闭", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 5, 0], [5, 3, 0]], 5)},
    ]
    for item in evaluated:
        item["route"].pop("distance_m")

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        prefix_distance_m=0,
    )

    schedule = policy["verification_schedule"]
    assert schedule["status"] == "predeparture_only"
    assert schedule["reason"] == "no_safe_shared_prefix_window"
    assert schedule["decision_sensitive"] is None
    assert schedule["route_cost_comparison"]["metric_status"] == "incomplete"
    assert schedule["route_cost_comparison"]["objective_supported"] is False
    assert schedule["response_deadline_epoch"] == departure


def test_scheduler_obeys_exhausted_manual_check_budget():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 3)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
    ]

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        prefix_distance_m=40, verification_budget=0,
    )

    schedule = policy["verification_schedule"]
    assert schedule["status"] == "budget_exhausted"
    assert schedule["decision_sensitive"] is True
    assert schedule["query_budget"] == 0


def test_legacy_threshold_environment_does_not_change_finite_scenario_rule(monkeypatch):
    departure = 1_900_000_000.0
    open_route = _route([[1, 2, 0], [2, 4, 0], [4, 9, 0]], 5.0)
    fallback_route = _route([[1, 2, 0], [2, 5, 0], [5, 9, 0]], 5.5)
    open_route["distance_m"] = 450
    fallback_route["distance_m"] = 650
    evaluated = [
        {"label": "确认开放", "route": open_route},
        {"label": "确认封闭", "route": fallback_route},
        {"label": "未知或超时", "route": fallback_route},
    ]
    inputs = {
        "question": "前方道路能否通行？", "prepared": _prepared(),
        "evaluated": evaluated, "fallback_label": "未知或超时",
        "departure_epoch": departure, "deadline_epoch": departure + 10 * 60,
        "prefix_duration_s": {"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        "prefix_distance_m": 40,
    }

    monkeypatch.setenv("CONDITIONAL_MIN_DISTANCE_SAVING_M", "100")
    old_setting = conditional_execution.synthesize_policy(**inputs)
    monkeypatch.setenv("CONDITIONAL_MIN_DISTANCE_SAVING_M", "250")
    new_setting = conditional_execution.synthesize_policy(**inputs)

    assert old_setting["verification_schedule"]["status"] == "scheduled"
    assert new_setting["verification_schedule"]["status"] == "scheduled"
    assert new_setting["verification_schedule"]["route_cost_comparison"][
        "worst_case_fallback_gap_m"
    ] == 200


@pytest.mark.parametrize(
    ("open_distance", "closed_distance", "fallback_distance", "expected_gaps"),
    [
        (300, 500, 500, {"verified_open": 200, "verified_closed": 0}),
        (600, 300, 500, {"verified_open": -100, "verified_closed": 200}),
    ],
)
def test_finite_scenario_rule_checks_open_and_closed_gaps(
    open_distance, closed_distance, fallback_distance, expected_gaps,
):
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 4)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 6, 0]], 6)},
    ]
    for item, distance in zip(evaluated, (open_distance, closed_distance, fallback_distance)):
        item["route"]["distance_m"] = distance

    schedule = _policy_for_routes(evaluated)["verification_schedule"]

    assert schedule["status"] == "scheduled"
    assert schedule["route_cost_comparison"]["scenario_fallback_gaps_m"] == expected_gaps
    assert schedule["route_cost_comparison"]["worst_case_fallback_gap_m"] == 200


def test_different_routes_with_equal_shortest_distance_do_not_claim_route_value():
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 3)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 7)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 6, 0]], 5)},
    ]
    for item in evaluated:
        item["route"]["distance_m"] = 500

    schedule = _policy_for_routes(evaluated)["verification_schedule"]

    assert schedule["status"] == "not_needed"
    assert schedule["decision_sensitive"] is False
    assert schedule["route_cost_comparison"]["worst_case_fallback_gap_m"] == 0


def test_unmatched_objective_or_anomalous_distance_stays_manual_optional():
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 3)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 6, 0]], 6)},
    ]
    for item in evaluated:
        item["route"]["route_state"]["strategy"]["name"] = "scenic"
        item["route"]["distance_m"] = -1

    schedule = _policy_for_routes(evaluated)["verification_schedule"]

    assert schedule["status"] == "manual_optional"
    assert schedule["decision_sensitive"] is None
    assert schedule["route_cost_comparison"]["metric_status"] == "incomplete"
    assert schedule["route_cost_comparison"]["objective_supported"] is False
    assert schedule["route_cost_comparison"]["metric_errors"]


def test_missing_distance_with_shared_prefix_stays_manual_optional():
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 3)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 6, 0]], 6)},
    ]
    for item in evaluated:
        item["route"].pop("distance_m")

    schedule = _policy_for_routes(evaluated)["verification_schedule"]

    assert schedule["status"] == "manual_optional"
    assert schedule["decision_sensitive"] is None
    assert schedule["route_cost_comparison"]["metric_status"] == "incomplete"


def test_deadline_infeasible_scenario_uses_fallback_and_has_zero_gap():
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 11)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
    ]
    departure = 1_900_000_000.0

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        prefix_distance_m=40,
    )

    schedule = policy["verification_schedule"]
    open_branch = next(item for item in policy["branches"]
                       if item["observation_outcome"] == "verified_open")
    assert open_branch["action"] == "follow_fallback"
    assert schedule["route_cost_comparison"]["scenario_fallback_gaps_m"]["verified_open"] == 0


@pytest.mark.parametrize("gap", [0.5e-6, 2e-6])
def test_distance_numeric_tolerance_is_deterministic(gap):
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 4)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 5)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 6, 0]], 6)},
    ]
    for item in evaluated:
        item["route"]["distance_m"] = 500
    evaluated[0]["route"]["distance_m"] = 500 - gap

    schedule = _policy_for_routes(evaluated)["verification_schedule"]

    assert schedule["status"] == ("scheduled" if gap > 1e-6 else "not_needed")


def test_policy_refuses_to_publish_when_fallback_misses_the_hard_deadline():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0], [2, 3, 0]], 4)},
        {"label": "确认封闭", "route": _route([[1, 2, 0], [2, 5, 0]], 12)},
        {"label": "未知或超时", "route": _route([[1, 2, 0], [2, 5, 0]], 12)},
    ]

    policy = conditional_execution.synthesize_policy(
        question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
        fallback_label="未知或超时", departure_epoch=departure,
        deadline_epoch=departure + 10 * 60,
        prefix_duration_s={"确认开放": 60, "确认封闭": 60, "未知或超时": 60},
        prefix_distance_m=0,
    )

    assert policy["status"] == "not_certified"
    assert policy["reason"] == "fallback_misses_deadline"


def test_policy_requires_verified_route_outputs_and_absolute_deadline():
    departure = 1_900_000_000.0
    evaluated = [
        {"label": "确认开放", "route": _route([[1, 2, 0]], 1)},
        {"label": "确认封闭", "route": _route([[1, 3, 0]], 2)},
        {"label": "未知或超时", "route": _route([[1, 3, 0]], 2)},
    ]
    evaluated[0]["route"]["route_verification"]["status"] = "unknown"
    with pytest.raises(conditional_execution.ConditionalPolicyError, match="必须通过路线核验"):
        conditional_execution.synthesize_policy(
            question="前方道路能否通行？", prepared=_prepared(), evaluated=evaluated,
            fallback_label="未知或超时", departure_epoch=departure,
            deadline_epoch=departure + 10 * 60,
            prefix_duration_s={"确认开放": 0, "确认封闭": 0, "未知或超时": 0},
            prefix_distance_m=0,
        )
