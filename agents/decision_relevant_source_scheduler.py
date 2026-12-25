"""Finite-scenario, minimax-regret source selection for route planning.

This research prototype assumes each candidate's declared scenario answers are
exact. It uses no source reliability probabilities and is not a production
estimate of information value or a full K-adaptability solver.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Any


_REGRET_TOLERANCE_M = 1e-9


def _finite_nonnegative(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite and non-negative")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be finite and non-negative") from None
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return parsed


def _scenario_rows(scenarios) -> list[dict]:
    if not isinstance(scenarios, (list, tuple)) or not scenarios:
        raise ValueError("scenarios must be a non-empty list or tuple")
    rows = []
    seen = set()
    for item in scenarios:
        if not isinstance(item, Mapping):
            raise ValueError("each scenario must be a mapping")
        scenario_id = item.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError("scenario_id must be a non-empty string")
        scenario_id = scenario_id.strip()
        if scenario_id in seen:
            raise ValueError("scenario_id values must be unique")
        seen.add(scenario_id)
        facts = item.get("facts")
        if not isinstance(facts, Mapping):
            raise ValueError("scenario facts must be a mapping")
        route_costs = item.get("route_costs_m")
        if not isinstance(route_costs, Mapping) or not route_costs:
            raise ValueError("route_costs_m must be a non-empty mapping")
        clean_costs = {}
        for route_id, raw_cost in route_costs.items():
            if not isinstance(route_id, str) or not route_id.strip():
                raise ValueError("route IDs must be non-empty strings")
            clean_costs[route_id.strip()] = (
                None if raw_cost is None else _finite_nonnegative(raw_cost, "route cost")
            )
        if all(cost is None for cost in clean_costs.values()):
            raise ValueError("each scenario must have a feasible route")
        rows.append({
            "scenario_id": scenario_id,
            "facts": dict(facts),
            "route_costs_m": clean_costs,
        })
    return rows


def _best_scenario_cost(scenario: dict) -> float:
    return min(cost for cost in scenario["route_costs_m"].values() if cost is not None)


def _worst_case_regret(scenarios: list[dict]) -> tuple[float, str]:
    """Return the minimax regret of one route that must cover this group."""
    common_routes = set(scenarios[0]["route_costs_m"])
    for scenario in scenarios[1:]:
        common_routes.intersection_update(scenario["route_costs_m"])
    common_routes = {
        route_id for route_id in common_routes
        if all(scenario["route_costs_m"][route_id] is not None for scenario in scenarios)
    }
    if not common_routes:
        raise ValueError("every scenario group must share at least one feasible route")
    regret_by_route = {
        route_id: max(
            scenario["route_costs_m"][route_id] - _best_scenario_cost(scenario)
            for scenario in scenarios
        )
        for route_id in common_routes
    }
    route_id, regret = min(regret_by_route.items(), key=lambda item: (item[1], item[0]))
    return regret, route_id


def _regret_summary(scenarios: list[dict]) -> dict:
    regret, route_id = _worst_case_regret(scenarios)
    return {
        "worst_case_route_regret_m": round(regret, 3),
        "best_robust_route_id": route_id,
        "scenario_count": len(scenarios),
    }


def _candidate_outcome(candidate: Mapping, scenario: dict, fields: tuple[str, ...]):
    answers = candidate.get("answers_by_scenario")
    if not isinstance(answers, Mapping) or scenario["scenario_id"] not in answers:
        raise ValueError("candidate must declare answers for every scenario")
    answer = answers[scenario["scenario_id"]]
    if not isinstance(answer, Mapping):
        raise ValueError("scenario answer must be a mapping")
    values = []
    for field in fields:
        value = answer.get(field)
        if not (
            value is None
            or isinstance(value, (str, bool, int))
            or (isinstance(value, float) and math.isfinite(value))
        ):
            raise ValueError("scenario answers must be finite JSON scalar values")
        values.append((field, value))
    return tuple(values)


def choose_decision_relevant_source(
    *, scenarios, candidates, mode: str, remaining_time_s: float,
    attempted_lineage_ids=(),
) -> dict:
    """Choose a timely source that most reduces worst-case route regret.

    Candidate answers partition a finite scenario set. For each answer group,
    compute the smallest worst-case route regret attainable by one route that
    remains feasible throughout that group. A candidate is considered useful
    only when its worst answer group strictly improves upon the no-query case.
    """
    rows = _scenario_rows(scenarios)
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("mode must be a non-empty string")
    remaining_time = _finite_nonnegative(remaining_time_s, "remaining_time_s")
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("candidates must be a list or tuple")
    if not isinstance(attempted_lineage_ids, (list, tuple, set, frozenset)):
        raise ValueError("attempted_lineage_ids must be a collection")
    if any(not isinstance(value, str) for value in attempted_lineage_ids):
        raise ValueError("attempted_lineage_ids must contain strings")
    attempted = set(attempted_lineage_ids)
    baseline = _regret_summary(rows)
    baseline_regret = baseline["worst_case_route_regret_m"]
    eligible = []
    excluded = []

    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        source_id = candidate.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            continue
        source_id = source_id.strip()
        if candidate.get("available", True) is not True:
            excluded.append({"source_id": source_id, "reason": "source_unavailable"})
            continue
        modes = candidate.get("modes")
        if modes is not None and (
            not isinstance(modes, (list, tuple, set, frozenset)) or mode not in modes
        ):
            excluded.append({"source_id": source_id, "reason": "mode_not_supported"})
            continue
        lineage = candidate.get("lineage_id")
        if isinstance(lineage, str) and lineage in attempted:
            excluded.append({"source_id": source_id, "reason": "source_lineage_already_attempted"})
            continue
        try:
            latency = _finite_nonnegative(candidate.get("max_latency_s"), "max_latency_s")
        except ValueError:
            excluded.append({"source_id": source_id, "reason": "latency_bound_missing_or_invalid"})
            continue
        if latency > remaining_time:
            excluded.append({"source_id": source_id, "reason": "latency_exceeds_remaining_time"})
            continue
        raw_fields = candidate.get("fields")
        if not isinstance(raw_fields, (list, tuple, set, frozenset)) or not raw_fields:
            excluded.append({"source_id": source_id, "reason": "no_declared_fields"})
            continue
        if any(not isinstance(field, str) or not field.strip() for field in raw_fields):
            raise ValueError("candidate fields must contain non-empty strings")
        fields = tuple(sorted(set(field.strip() for field in raw_fields)))
        groups = defaultdict(list)
        for scenario in rows:
            groups[_candidate_outcome(candidate, scenario, fields)].append(scenario)
        group_summaries = [_regret_summary(group) for group in groups.values()]
        worst_group = max(
            group_summaries,
            key=lambda summary: summary["worst_case_route_regret_m"],
        )
        residual_regret = worst_group["worst_case_route_regret_m"]
        if residual_regret >= baseline_regret - _REGRET_TOLERANCE_M:
            excluded.append({"source_id": source_id, "reason": "no_route_regret_reduction"})
            continue
        eligible.append((
            residual_regret, latency, source_id, fields, worst_group, len(groups),
        ))

    if not eligible:
        return {
            "status": "retain_contingency",
            "reason": "no_eligible_source_reduces_worst_case_route_regret_before_deadline",
            "baseline": baseline,
            "probability_model_used": False,
            "perfect_answer_assumption": True,
            "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
        }

    residual_regret, latency, source_id, fields, worst_group, outcome_count = min(eligible)
    for _regret, _latency, other_id, _fields, _group, _count in eligible:
        if other_id != source_id:
            excluded.append({"source_id": other_id, "reason": "ranked_below_selected_source"})
    return {
        "status": "scheduled",
        "source_id": source_id,
        "fields": list(fields),
        "max_latency_s": latency,
        "outcome_group_count": outcome_count,
        "baseline": baseline,
        "worst_case_after_query": worst_group,
        "ranking_rule": "minimize_worst_case_route_regret_then_latency_then_source_id",
        "probability_model_used": False,
        "perfect_answer_assumption": True,
        "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
    }
