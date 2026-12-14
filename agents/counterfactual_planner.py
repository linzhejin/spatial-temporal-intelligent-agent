"""Finite-hypothesis route planning with a counterfactual commit gate.

The model proposes plausible readings; this module commits only when verified
route decisions are invariant across those readings. It does not assign
uncalibrated probabilities to user intent or road conditions.
"""
from __future__ import annotations

from copy import deepcopy
import json


_SCENARIO_FIELDS = {"start", "end", "mode", "strategy", "constraints", "departure_time"}


class ScenarioInputError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _scenario_constraints(base: dict, override: dict) -> dict:
    """Merge uncertain constraints without weakening confirmed constraints."""
    base = base if isinstance(base, dict) else {}
    merged = deepcopy(base)
    for key, value in override.items():
        if key == "excluded_edge_ids":
            if not isinstance(value, list):
                raise ValueError("scenario excluded_edge_ids must be a list")
            combined = [*(merged.get(key) or []), *value]
            unique = []
            seen = set()
            for edge in combined:
                signature = json.dumps(
                    edge, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                )
                if signature not in seen:
                    seen.add(signature)
                    unique.append(deepcopy(edge))
            merged[key] = unique
        else:
            merged[key] = value

    for field in ("avoid_steps", "require_verified_accessibility"):
        if base.get(field) is True and merged.get(field) is not True:
            raise ValueError(f"scenario cannot relax confirmed constraint: {field}")
    if base.get("slope") == "avoid" and merged.get("slope") != "avoid":
        raise ValueError("scenario cannot relax confirmed constraint: slope")
    for field in ("max_distance_m", "max_duration_s"):
        prior, candidate = base.get(field), merged.get(field)
        if prior is not None and (candidate is None or float(candidate) > float(prior)):
            raise ValueError(f"scenario cannot relax confirmed constraint: {field}")
    return merged


def _scenario_endpoint(base: dict, override: dict) -> dict:
    """Allow same-name candidate disambiguation, never endpoint substitution."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise ValueError("scenario endpoint must be an object")
    if str(base.get("name") or "").strip() != str(override.get("name") or "").strip():
        raise ValueError("scenario cannot replace the user's endpoint name")
    for field in ("poi_id", "type", "lng", "lat", "coordinates"):
        if field in base and field in override and override[field] != base[field]:
            raise ValueError(f"scenario cannot replace confirmed endpoint field: {field}")
    if override.get("type") == "coord" and base.get("type") != "coord":
        raise ValueError("scenario cannot change a named endpoint into a coordinate")
    if any(field in override for field in ("lng", "lat", "coordinates")) and not any(
            field in base for field in ("lng", "lat", "coordinates")):
        raise ValueError("scenario cannot invent endpoint coordinates")
    merged = deepcopy(base)
    merged.update(deepcopy(override))
    return merged


def prepare_scenarios(args: dict) -> tuple[str, list[tuple[str, str | None, dict]]]:
    """Validate the finite intent set and materialize each complete route input."""
    question = args.get("decision_question")
    scenarios = args.get("decision_scenarios")
    if not isinstance(question, str) or not question.strip() or len(question.strip()) > 240:
        raise ScenarioInputError(
            "invalid_decision_question",
            "路线解释存在歧义时，必须给出能区分方案的简短问题。",
        )
    if not isinstance(scenarios, list) or not 2 <= len(scenarios) <= 4:
        raise ScenarioInputError(
            "invalid_decision_scenarios", "反事实路线至少需要 2 种、最多 4 种解释。",
        )

    labels: set[str] = set()
    execution_mode = args.get("execution_policy") is not None
    prepared: list[tuple[str, str | None, dict]] = []
    base_args = deepcopy(args)
    base_args.pop("decision_question", None)
    base_args.pop("decision_scenarios", None)
    base_args.pop("execution_policy", None)
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            raise ScenarioInputError("invalid_decision_scenarios", "方案格式无效。")
        label, overrides = scenario.get("label"), scenario.get("overrides")
        outcome = scenario.get("observation_outcome")
        if (not isinstance(label, str) or not label.strip() or len(label) > 80
                or label.strip() in labels or not isinstance(overrides, dict)
                or not overrides or set(overrides) - _SCENARIO_FIELDS):
            raise ScenarioInputError(
                "invalid_decision_scenarios",
                "每种解释必须有不同名称，并且只修改起点、终点、方式、策略、约束或出发时间。",
            )
        labels.add(label.strip())
        if execution_mode and outcome not in {"verified_open", "verified_closed", "unknown"}:
            raise ScenarioInputError(
                "invalid_execution_scenarios",
                "条件执行情景必须标明已核实开放、已核实封闭或未知结果。",
            )
        if not execution_mode and outcome is not None:
            raise ScenarioInputError(
                "unexpected_execution_outcome",
                "只有启用条件执行策略时才能填写观测结果类型。",
            )
        candidate = deepcopy(base_args)
        for field, value in overrides.items():
            if field in {"start", "end"}:
                try:
                    candidate[field] = _scenario_endpoint(base_args.get(field), value)
                except (TypeError, ValueError) as exc:
                    raise ScenarioInputError(
                        "scenario_changes_explicit_endpoint", str(exc),
                    ) from None
            elif field == "constraints":
                if not isinstance(value, dict):
                    raise ScenarioInputError("invalid_decision_scenarios", "情景约束必须是对象。")
                try:
                    candidate["constraints"] = _scenario_constraints(
                        candidate.get("constraints") or {}, value,
                    )
                except (TypeError, ValueError) as exc:
                    raise ScenarioInputError(
                        "scenario_relaxes_confirmed_constraint", str(exc),
                    ) from None
            elif (field in {"mode", "strategy", "departure_time"}
                  and field in base_args and base_args[field] != value):
                raise ScenarioInputError(
                    "scenario_changes_explicit_choice",
                    f"反事实方案不能替换已明确的 {field}。",
                )
            else:
                candidate[field] = deepcopy(value)
        prepared.append((label.strip(), outcome, candidate))
    return question.strip(), prepared


def _route_signature(route: dict) -> tuple:
    """Compare physical decisions, not wording or metric formatting."""
    state = route.get("route_state") if isinstance(route, dict) else {}
    state = state if isinstance(state, dict) else {}
    edges = route.get("recommended_edge_ids") or route.get("recommended_edges") or []
    return (
        route.get("mode"),
        tuple(tuple(edge) for edge in edges),
        json.dumps(state.get("start"), ensure_ascii=False, sort_keys=True, default=str),
        json.dumps(state.get("end"), ensure_ascii=False, sort_keys=True, default=str),
    )


def _route_summary(label: str, result: dict, route: dict | None = None) -> dict:
    if route is None:
        return {"label": label, "feasible": False,
                "reason": result.get("reason_code") or result.get("error")}
    return {
        "label": label,
        "feasible": True,
        "mode": route.get("mode"),
        "distance_m": route.get("distance_m"),
        "duration_min": route.get("duration_min"),
        "start": route.get("start_name"),
        "end": route.get("end_name"),
    }


def decide_route(question: str, evaluated: list[dict]) -> tuple[dict, dict | None]:
    """Commit an invariant route or return a clarification artifact.

    Each item in ``evaluated`` contains ``label``, ``result`` and optional
    verified ``route``. Route failures are handled conservatively.
    """
    failed = [item for item in evaluated if item["route"] is None]
    if failed:
        non_path_errors = [item for item in failed
                           if item["result"].get("reason_code") != "graph_no_path"]
        if non_path_errors:
            return {
                "error": "decision_scenario_evaluation_failed",
                "message": "有一种路线解释未能完成解析或核验，本轮没有提交路线。",
                "scenario_results": [
                    _route_summary(item["label"], item["result"], item["route"])
                    for item in evaluated
                ],
            }, None
        if not any(item["route"] is not None for item in evaluated):
            return failed[0]["result"], None
        divergent = True
    else:
        signatures = {_route_signature(item["route"]) for item in evaluated}
        divergent = len(signatures) > 1

    summaries = [
        _route_summary(item["label"], item["result"], item["route"])
        for item in evaluated
    ]
    if divergent:
        clarification = {
            "question": question,
            "options": [item["label"] for item in evaluated],
            "slot": "route_decision",
            "decision_basis": "counterfactual_route_divergence",
        }
        return {
            "decision_status": "clarification_needed",
            "message": question,
            "scenario_results": summaries,
            "reason": "plausible interpretations produce different routes or feasibility",
        }, {"clarify": clarification}

    route = deepcopy(evaluated[0]["route"])
    route["decision_policy"] = {
        "method": "counterfactual_route_invariance",
        "scenario_count": len(evaluated),
        "scenario_labels": [item["label"] for item in evaluated],
        "invariant": True,
        "snapshot_shared": True,
    }
    return {
        **route,
        "decision_status": "route_invariant",
        "scenario_results": summaries,
        "decision_policy": route["decision_policy"],
    }, {"route": route}
