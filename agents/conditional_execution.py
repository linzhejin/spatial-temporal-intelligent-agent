"""Conservative policy synthesis for one bounded route-observation fork.

The policy starts a check at departure, follows only the shared directed-edge
prefix while the result is pending, and commits to an outcome branch only if
the matching observation arrives before that prefix ends. Unknown, late, and
invalid observations select the precomputed fallback.
"""

from __future__ import annotations

import math


class ConditionalPolicyError(ValueError):
    """The supplied finite scenario set cannot support a causal policy."""


_OUTCOMES = {"verified_open", "verified_closed", "unknown"}
_DISTANCE_NUMERIC_TOLERANCE_M = 1e-6


def edge_set(value) -> set[tuple[int, int, int]]:
    """Normalize exact directed multigraph edge IDs or reject ambiguous data."""
    if value is None:
        return set()
    if not isinstance(value, list):
        raise ConditionalPolicyError("情景排除边必须是有向道路边列表。")
    out = set()
    for edge in value:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ConditionalPolicyError("情景排除边必须包含起点、终点和道路边编号。")
        if any(isinstance(item, bool) for item in edge):
            raise ConditionalPolicyError("情景道路边编号无效。")
        try:
            parsed = tuple(int(item) for item in edge)
        except (TypeError, ValueError):
            raise ConditionalPolicyError("情景道路边编号无效。") from None
        if any(str(parsed[index]) != str(edge[index]).strip()
               for index in range(3)):
            raise ConditionalPolicyError("情景道路边编号无效。")
        out.add(parsed)
    return out


def validate_scenario_contract(
    base_args: dict,
    prepared: list[tuple[str, str | None, dict]],
    fallback_label: str,
) -> None:
    """Require road-only branches and a fallback that avoids every uncertain edge."""
    if not isinstance(fallback_label, str) or not fallback_label.strip():
        raise ConditionalPolicyError("必须指定未知或超时情况下使用的保底情景。")
    if len(prepared) != 3:
        raise ConditionalPolicyError("首版条件执行需要且只接受开放、封闭和未知三种情景。")
    outcomes = [outcome for _label, outcome, _args in prepared]
    if (any(outcome not in _OUTCOMES for outcome in outcomes)
            or outcomes.count("unknown") != 1
            or outcomes.count("verified_open") != 1
            or outcomes.count("verified_closed") != 1):
        raise ConditionalPolicyError("情景必须覆盖已核实开放、已核实封闭和未知结果。")

    by_label = {label: args for label, _outcome, args in prepared}
    if fallback_label not in by_label:
        raise ConditionalPolicyError("指定的保底情景不存在。")
    unknown = next(item for item in prepared if item[1] == "unknown")
    if unknown[0] != fallback_label:
        raise ConditionalPolicyError("未知或超时情景必须就是保底情景。")

    comparable_fields = ("start", "end", "mode", "strategy", "departure_time")
    for label, _outcome, candidate in prepared:
        if any(candidate.get(field) != base_args.get(field)
               for field in comparable_fields):
            raise ConditionalPolicyError("条件执行情景只能改变不确定道路，不得改变起终点、方式、策略或出发时刻。")
        base_constraints = base_args.get("constraints") or {}
        candidate_constraints = candidate.get("constraints") or {}
        if not isinstance(candidate_constraints, dict):
            raise ConditionalPolicyError("情景约束格式无效。")
        if ({key: value for key, value in candidate_constraints.items()
             if key != "excluded_edge_ids"}
                != {key: value for key, value in base_constraints.items()
                   if key != "excluded_edge_ids"}):
            raise ConditionalPolicyError("条件执行情景只能增补待核实道路的排除边。")

    base_excluded = edge_set(
        (base_args.get("constraints") or {}).get("excluded_edge_ids")
    )
    exclusions = {
        label: edge_set((args.get("constraints") or {}).get("excluded_edge_ids"))
        for label, _outcome, args in prepared
    }
    uncertain = set().union(*(items - base_excluded for items in exclusions.values()))
    if not uncertain:
        raise ConditionalPolicyError("情景没有定义任何待核实的有向道路边。")
    open_scenarios = [label for label, outcome, _args in prepared
                      if outcome == "verified_open"]
    if any(exclusions[label] & uncertain for label in open_scenarios):
        raise ConditionalPolicyError("已核实开放情景仍排除了待核实道路，无法构造开放分支。")
    if not uncertain <= exclusions[fallback_label]:
        raise ConditionalPolicyError("保底情景必须绕开所有待核实封闭道路。")
    if not any(exclusions[label] & uncertain for label, outcome, _args in prepared
               if outcome == "verified_closed"):
        raise ConditionalPolicyError("已核实封闭情景没有排除待核实道路。")


def _route_edges(route: dict) -> list[tuple[int, int, int]]:
    raw = route.get("recommended_edge_ids") or route.get("recommended_edges")
    if not isinstance(raw, list):
        raise ConditionalPolicyError("条件路线缺少已核验的有向道路边。")
    if not raw:
        return []
    return [edge_set([edge]).pop() for edge in raw]


def common_prefix(routes: list[dict]) -> list[tuple[int, int, int]]:
    """Return the longest exact, directed edge prefix shared by all routes."""
    paths = [_route_edges(route) for route in routes]
    if not paths:
        return []
    limit = min(map(len, paths))
    prefix = []
    for index in range(limit):
        edge = paths[0][index]
        if any(path[index] != edge for path in paths[1:]):
            break
        prefix.append(edge)
    return prefix


def _verification_schedule(
    *,
    branches: list[dict],
    by_label: dict,
    prepared: list[tuple[str, str | None, dict]],
    prefix: list[tuple[int, int, int]],
    cutoff_epoch: float,
    departure_epoch: float,
    verification_budget: int,
) -> dict:
    """Use a finite-scenario fallback-gap trigger for optional checking.

    This local deterministic rule is neither classical minmax-regret path
    optimization nor value-of-information optimization. It models no outcome
    probabilities, query reliability, query cost, or query latency.
    """
    branches_by_outcome = {item["observation_outcome"]: item for item in branches}
    fallback_route = by_label[branches_by_outcome["unknown"]["route_label"]]["route"]
    fallback_edges = _route_edges(fallback_route)
    prepared_by_outcome = {outcome: args for _label, outcome, args in prepared}
    base_excluded = edge_set(
        (prepared_by_outcome["verified_open"].get("constraints") or {})
        .get("excluded_edge_ids")
    )
    all_excluded = set().union(*(
        edge_set((args.get("constraints") or {}).get("excluded_edge_ids"))
        for _label, _outcome, args in prepared
    ))
    uncertain_edges = all_excluded - base_excluded
    scenario_gaps = {}
    scenario_paths = {"unknown": fallback_edges}
    metric_errors = []
    strategy_names = set()

    def distance_m(route, label):
        field = "recommended_length_m"
        raw = route.get(field)
        if raw is None:
            field = "distance_m"
            raw = route.get(field)
        if isinstance(raw, bool):
            metric_errors.append(f"{label}:{field}:boolean")
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            metric_errors.append(f"{label}:{field}:missing_or_non_numeric")
            return None
        if not math.isfinite(value) or value < 0:
            metric_errors.append(f"{label}:{field}:negative_or_non_finite")
            return None
        if value == 0 and _route_edges(route):
            metric_errors.append(f"{label}:{field}:zero_for_nonempty_route")
            return None
        return value

    fallback_distance_m = distance_m(fallback_route, "unknown_fallback")
    fallback_strategy = (
        (((fallback_route.get("route_state") or {}).get("strategy") or {}).get("name"))
    )
    strategy_names.add(fallback_strategy)
    for outcome in ("verified_open", "verified_closed"):
        branch = branches_by_outcome[outcome]
        route = by_label[branch["route_label"]]["route"]
        if branch["action"] != "select_route":
            route = fallback_route
        scenario_paths[outcome] = _route_edges(route)
        strategy = (((route.get("route_state") or {}).get("strategy") or {}).get("name"))
        strategy_names.add(strategy)
        if branch["action"] != "select_route":
            # A deadline-infeasible scenario has already fallen back.
            scenario_gaps[outcome] = 0.0
        else:
            selected_distance_m = distance_m(route, outcome)
            if fallback_distance_m is None or selected_distance_m is None:
                scenario_gaps[outcome] = None
            else:
                scenario_gaps[outcome] = fallback_distance_m - selected_distance_m

    objective_supported = strategy_names == {"shortest"}
    metrics_complete = (
        fallback_distance_m is not None
        and all(gap is not None for gap in scenario_gaps.values())
    )
    supported_comparison = objective_supported and metrics_complete
    same_route = all(path == fallback_edges for path in scenario_paths.values())
    candidate_edge_validity_changes = any(
        bool(set(path) & uncertain_edges) != bool(set(fallback_edges) & uncertain_edges)
        for outcome, path in scenario_paths.items() if outcome != "unknown"
    )
    positive_gaps = {
        outcome: max(0.0, gap) if gap is not None else None
        for outcome, gap in scenario_gaps.items()
    }
    worst_case_fallback_gap_m = (
        max(positive_gaps.values()) if supported_comparison else None
    )
    decision_sensitive = (
        worst_case_fallback_gap_m > _DISTANCE_NUMERIC_TOLERANCE_M
        if supported_comparison else None
    )
    manual_optional = not supported_comparison
    cost_basis = {
        "fallback_distance_m": fallback_distance_m,
        "scenario_fallback_gaps_m": scenario_gaps,
        "positive_scenario_gaps_m": positive_gaps,
        "worst_case_fallback_gap_m": worst_case_fallback_gap_m,
        "numeric_tolerance_m": _DISTANCE_NUMERIC_TOLERANCE_M,
        "objective": next(iter(strategy_names)) if len(strategy_names) == 1 else "mixed_or_unknown",
        "objective_supported": supported_comparison,
        "metric_status": "available" if metrics_complete else "incomplete",
        "metric_errors": metric_errors,
        "candidate_edge_validity_changes": candidate_edge_validity_changes,
        "scenario_actions": {
            outcome: branches_by_outcome[outcome]["action"]
            for outcome in ("verified_open", "verified_closed")
        },
        "uncertain_edges": sorted(uncertain_edges),
        "comparison": (
            "shortest: max over verified_open and verified_closed of "
            "max(0, unknown_fallback_distance - feasible_scenario_route_distance); "
            "ETA is used only for the hard arrival deadline"
        ),
        "rule_name": "finite_scenario_worst_case_fallback_gap_v2",
        "query_cost_latency_or_reliability_modeled": False,
        "classical_minmax_regret_optimized": False,
    }

    if supported_comparison and (same_route or not decision_sensitive):
        return {
            "status": "not_needed",
            "reason": "same_route_for_all_outcomes" if same_route
                else "no_positive_finite_scenario_fallback_gap",
            "decision_sensitive": False,
            "query_budget": 0,
            "query_kind": "manual_user_observation",
            "query_budget_unit": "manual_observation_attempt",
            "budget_scope": "one_conditional_policy_only",
            "source_tool_calls": 0,
            "blocking": False,
            "response_deadline_epoch": None,
            "response_latency_assumption": "none; no observation is requested",
            "route_cost_comparison": cost_basis,
        }

    if verification_budget <= 0:
        return {
            "status": "budget_exhausted",
            "reason": "manual_observation_budget_exhausted",
            "decision_sensitive": decision_sensitive,
            "query_budget": 0,
            "query_kind": "manual_user_observation",
            "query_budget_unit": "manual_observation_attempt",
            "budget_scope": "one_conditional_policy_only",
            "source_tool_calls": 0,
            "blocking": False,
            "response_deadline_epoch": None,
            "response_latency_assumption": "none; fallback remains active",
            "route_cost_comparison": cost_basis,
        }

    if not prefix or cutoff_epoch <= departure_epoch:
        return {
            "status": "predeparture_only",
            "reason": "no_safe_shared_prefix_window",
            "decision_sensitive": decision_sensitive,
            "query_budget": 1,
            "query_kind": "manual_user_observation",
            "query_budget_unit": "manual_observation_attempt",
            "budget_scope": "one_conditional_policy_only",
            "source_tool_calls": 0,
            "blocking": False,
            "response_deadline_epoch": departure_epoch,
            "response_latency_assumption": "none; absent_or_late_result_uses_fallback",
            "route_cost_comparison": cost_basis,
        }

    return {
        "status": "manual_optional" if manual_optional else "scheduled",
        "reason": "objective_or_metrics_unsupported" if manual_optional
            else "positive_finite_scenario_worst_case_fallback_gap",
        "decision_sensitive": decision_sensitive,
        "query_budget": 1,
        "query_kind": "manual_user_observation",
        "query_budget_unit": "manual_observation_attempt",
        "budget_scope": "one_conditional_policy_only",
        "source_tool_calls": 0,
        "blocking": False,
        "response_deadline_epoch": cutoff_epoch,
        "response_latency_assumption": "none; absent_or_late_result_uses_fallback",
        "available_response_window_s": cutoff_epoch - departure_epoch,
        "route_cost_comparison": cost_basis,
    }


def synthesize_policy(
    *,
    question: str,
    prepared: list[tuple[str, str | None, dict]],
    evaluated: list[dict],
    fallback_label: str,
    departure_epoch: float,
    deadline_epoch: float,
    prefix_duration_s: dict[str, float],
    prefix_distance_m: float,
    verification_budget: int = 1,
) -> dict:
    """Build one causal branch policy with a time-feasible unknown fallback."""
    if (isinstance(verification_budget, bool)
            or not isinstance(verification_budget, int)
            or verification_budget < 0):
        raise ConditionalPolicyError("人工查证预算必须是非负整数。")
    by_label = {item.get("label"): item for item in evaluated}
    outcomes = {label: outcome for label, outcome, _args in prepared}
    if len(by_label) != len(evaluated) or set(by_label) != set(outcomes):
        raise ConditionalPolicyError("条件路线结果与情景定义不匹配。")
    if (not math.isfinite(float(departure_epoch))
            or not math.isfinite(float(deadline_epoch))
            or deadline_epoch <= departure_epoch):
        raise ConditionalPolicyError("到达截止时间必须晚于本次规划时刻。")

    fallback_item = by_label[fallback_label]
    fallback_route = fallback_item.get("route")
    if not isinstance(fallback_route, dict):
        raise ConditionalPolicyError("保底路线没有通过路线核验。")
    routes = []
    durations = {}
    for label, item in by_label.items():
        route = item.get("route")
        if (not isinstance(route, dict)
                or not isinstance(route.get("route_state"), dict)
                or (route.get("route_verification") or {}).get("status") != "pass"):
            raise ConditionalPolicyError("每个条件分支都必须通过路线核验。")
        raw_duration = route.get("duration_min")
        try:
            duration_s = float(raw_duration) * 60.0
        except (TypeError, ValueError):
            raise ConditionalPolicyError("条件路线缺少有效的路网时间估算。") from None
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ConditionalPolicyError("条件路线时间估算无效。")
        durations[label] = duration_s
        routes.append(route)

    fallback_arrival = departure_epoch + durations[fallback_label]
    if fallback_arrival > deadline_epoch:
        return {
            "status": "not_certified",
            "reason": "fallback_misses_deadline",
            "fallback_label": fallback_label,
            "fallback_arrival_epoch": fallback_arrival,
            "arrival_deadline_epoch": deadline_epoch,
            "fallback_slack_s": deadline_epoch - fallback_arrival,
            "message": "未知或超时情况下的保底路线无法在截止时间前到达，因此不提交条件执行策略。",
        }

    prefix = common_prefix(routes)
    if set(prefix_duration_s) != set(by_label):
        raise ConditionalPolicyError("共同路段时间与情景结果不匹配。")
    prefix_durations = []
    for label, raw in prefix_duration_s.items():
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ConditionalPolicyError("共同路段时间估算无效。") from None
        if not math.isfinite(value) or value < 0:
            raise ConditionalPolicyError("共同路段时间估算无效。")
        prefix_durations.append(value)
    # The earliest plausible arrival at the fork is the safe observation cutoff.
    cutoff_epoch = departure_epoch + min(prefix_durations, default=0.0)
    try:
        shared_prefix_distance_m = float(prefix_distance_m)
    except (TypeError, ValueError):
        raise ConditionalPolicyError("共同路段距离估算无效。") from None
    if not math.isfinite(shared_prefix_distance_m) or shared_prefix_distance_m < 0:
        raise ConditionalPolicyError("共同路段距离估算无效。")
    if (len(prefix) == 0) != (shared_prefix_distance_m == 0):
        raise ConditionalPolicyError("共同路段边数与距离估算不匹配。")

    branches = []
    for label, item in by_label.items():
        arrival = departure_epoch + durations[label]
        feasible = arrival <= deadline_epoch
        outcome = outcomes[label]
        branches.append({
            "label": label,
            "observation_outcome": outcome,
            "action": "follow_fallback" if outcome == "unknown" or not feasible else "select_route",
            "route_label": fallback_label if outcome == "unknown" or not feasible else label,
            "arrival_epoch": arrival,
            "deadline_feasible_in_model": feasible,
            "edge_count": len(_route_edges(item["route"])),
        })

    verification_schedule = _verification_schedule(
        branches=branches,
        by_label=by_label,
        prepared=prepared,
        prefix=prefix,
        cutoff_epoch=cutoff_epoch,
        departure_epoch=departure_epoch,
        verification_budget=verification_budget,
    )
    query_timing = {
        "scheduled": "manual_check_during_shared_prefix",
        "manual_optional": "optional_manual_check_during_shared_prefix",
        "predeparture_only": "manual_check_before_departure",
        "not_needed": "no_query_route_equivalent",
        "budget_exhausted": "manual_check_unavailable_fallback",
    }[verification_schedule["status"]]

    return {
        "status": "ready",
        "method": "shared_prefix_observation_with_deadline_fallback",
        "query": question,
        "query_timing": query_timing,
        "verification_schedule": verification_schedule,
        "shared_prefix_edge_ids": [list(edge) for edge in prefix],
        "shared_prefix_edge_count": len(prefix),
        "shared_prefix_distance_m": shared_prefix_distance_m,
        "observation_cutoff_after_start_s": min(prefix_durations, default=0.0),
        "observation_cutoff_epoch": cutoff_epoch,
        "fallback_label": fallback_label,
        "fallback_deadline_slack_s": deadline_epoch - fallback_arrival,
        "arrival_deadline_epoch": deadline_epoch,
        "branches": branches,
        "late_or_invalid_observation": "follow_fallback",
        "non_anticipativity": "actions before an observation cutoff depend only on the shared route history; no branch uses an unreceived result",
        "guarantee_scope": "model_feasible_for_the_supplied_scenarios_and_route_time_estimates",
    }
