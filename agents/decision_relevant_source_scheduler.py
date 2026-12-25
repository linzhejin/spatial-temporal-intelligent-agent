"""Scenario-based source selection by route-decision ambiguity reduction.

This deterministic research prototype assumes each candidate's declared
scenario answers are exact. It uses no source reliability probabilities and
must not be treated as a production estimate of information value.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Any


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


def _ambiguity(scenarios: list[dict]) -> tuple[tuple[int, int, float], dict]:
    routes = {(item["reachable"], item["route_id"]) for item in scenarios}
    reachable = {item["reachable"] for item in scenarios}
    costs = [item["route_cost_m"] for item in scenarios if item["reachable"]]
    spread = max(costs) - min(costs) if costs else 0.0
    key = (int(len(reachable) > 1), len(routes), spread)
    return key, {
        "reachability_ambiguous": bool(key[0]),
        "distinct_route_count": key[1],
        "route_cost_range_m": round(spread, 3),
    }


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
        if not isinstance(item.get("reachable"), bool):
            raise ValueError("scenario reachable must be a bool")
        route_id = item.get("route_id")
        if route_id is not None and (not isinstance(route_id, str) or not route_id):
            raise ValueError("route_id must be a non-empty string or None")
        rows.append({
            "scenario_id": scenario_id,
            "facts": dict(facts),
            "route_id": route_id,
            "reachable": item["reachable"],
            "route_cost_m": _finite_nonnegative(item.get("route_cost_m"), "route_cost_m"),
        })
    return rows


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
    """Choose a timely source that best separates materially different routes.

    Scenarios are finite alternatives already evaluated by the route planner.
    Each candidate supplies exact answers for the candidate fields in every
    scenario. The source partitions scenarios by those answers. The ranking
    minimizes the worst remaining route ambiguity, then latency, then ID.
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
    base_key, base_view = _ambiguity(rows)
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
        if modes is not None and (not isinstance(modes, (list, tuple, set, frozenset))
                                  or mode not in modes):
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
        group_keys = [_ambiguity(group)[0] for group in groups.values()]
        worst_key = max(group_keys)
        if worst_key >= base_key:
            excluded.append({"source_id": source_id, "reason": "no_route_decision_reduction"})
            continue
        _, worst_view = _ambiguity(max(groups.values(), key=lambda group: _ambiguity(group)[0]))
        eligible.append((worst_key, latency, source_id, fields, worst_view, len(groups)))

    if not eligible:
        return {
            "status": "retain_contingency",
            "reason": "no_eligible_source_reduces_route_ambiguity_before_deadline",
            "baseline_ambiguity": base_view,
            "probability_model_used": False,
            "perfect_answer_assumption": True,
            "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
        }

    worst_key, latency, source_id, fields, worst_view, outcome_count = min(eligible)
    for _key, _latency, other_id, _fields, _view, _count in eligible:
        if other_id != source_id:
            excluded.append({"source_id": other_id, "reason": "ranked_below_selected_source"})
    return {
        "status": "scheduled",
        "source_id": source_id,
        "fields": list(fields),
        "max_latency_s": latency,
        "outcome_group_count": outcome_count,
        "baseline_ambiguity": base_view,
        "worst_case_remaining_ambiguity": worst_view,
        "ranking_rule": "minimize_worst_case_route_ambiguity_then_latency_then_source_id",
        "probability_model_used": False,
        "perfect_answer_assumption": True,
        "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
    }
