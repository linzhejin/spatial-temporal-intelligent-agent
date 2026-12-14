import pytest

from agents import conditional_execution


def _route(edges, duration_min):
    return {
        "mode": "walk",
        "duration_min": duration_min,
        "recommended_edge_ids": edges,
        "route_state": {"start": {"name": "A"}, "end": {"name": "B"}},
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
    unknown = next(item for item in policy["branches"] if item["label"] == "未知或超时")
    assert unknown["action"] == "follow_fallback"
    assert unknown["route_label"] == "未知或超时"
    assert policy["late_or_invalid_observation"] == "follow_fallback"
    assert "no branch uses an unreceived result" in policy["non_anticipativity"]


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
