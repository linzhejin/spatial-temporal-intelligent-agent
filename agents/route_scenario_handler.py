"""Counterfactual route planning and bounded conditional execution."""

from __future__ import annotations

import logging
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from agents import counterfactual_planner
from spatial import temporal_routing

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteScenarioDependencies:
    """Tool-boundary services used to evaluate route scenario alternatives."""

    conditional_prefix_distance_m: Callable[..., float]
    conditional_prefix_durations: Callable[..., dict[str, float]]
    conditional_route_option: Callable[[dict], dict]
    ensure_graph: Callable[[], Any]
    prepare_route_context: Callable[..., tuple[Any, Any]]
    query_scene_evidence: Callable[..., tuple[Any, Any]]
    scene_collection_attempted: Callable[..., bool]
    scene_evidence_clarification: Callable[..., tuple[Any, Any]]
    tool_plan_route: Callable[..., tuple[Any, Any]]
    get_routing_index: Callable[[Any], Any]


def plan_route_scenarios(args: dict, ctx: dict | None, *, dependencies: RouteScenarioDependencies):
    """Counterfactually plan plausible readings, then commit only an invariant route."""
    execution_settings = args.get("execution_policy")
    if isinstance(execution_settings, dict):
        execution_settings = deepcopy(execution_settings)
    execution_deadline = None
    if execution_settings is not None:
        if not isinstance(execution_settings, dict):
            return {"error": "invalid_execution_policy", "message": "条件执行设置格式无效。"}, None
        deadline_text = execution_settings.get("arrival_deadline")
        if not isinstance(deadline_text, str) or not deadline_text.strip():
            return {"error": "invalid_execution_policy", "message": "条件执行需要用户确认的绝对到达截止时间。"}, None
        try:
            planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                            if isinstance(ctx, dict) else None) or time.time()
            execution_deadline = temporal_routing.parse_departure_time(
                deadline_text, now=planning_now,
            )
        except (ValueError, TypeError) as exc:
            return {"error": "invalid_execution_policy", "message": str(exc)}, None

    scene_error, scene_evidence = dependencies.query_scene_evidence(args, ctx)
    if scene_error:
        return scene_error, None
    scenario_args = args
    generated_scene_policy = None
    selected_scene_ids = (
        execution_settings.get("scene_clue_ids")
        if isinstance(execution_settings, dict) else None
    )
    has_unverified_scene = bool(
        scene_evidence and (
            scene_evidence.get("status") != "adopted_evidence_found"
            or scene_evidence.get("unverified_clue_count")
        )
    )
    if (execution_settings is not None and not selected_scene_ids
            and args.get("decision_scenarios") is None and has_unverified_scene):
        pending_ids = [
            item.get("clue_id") for item in (scene_evidence.get("clues") or [])
            if isinstance(item, dict) and item.get("status") in {"pending", "reviewing"}
            and isinstance(item.get("clue_id"), str) and item.get("clue_id")
        ]
        # Use only records returned by this exact keyword query. The scene
        # builder rejects multiple roads, scopes, or conflicting fields.
        if 1 <= len(pending_ids) <= 5:
            selected_scene_ids = pending_ids
        elif len(pending_ids) > 5:
            return {
                "error": "too_many_scene_clues_for_conditional_route",
                "message": "本次查询返回的待核实线索超过条件路线可安全核对的数量，请缩小道路关键词后重试。",
            }, None
    if has_unverified_scene and selected_scene_ids:
        if args.get("decision_scenarios") is not None:
            return {
                "error": "scene_clue_scenarios_conflict",
                "message": "带待核实线索生成条件路线时，路线分支由服务端根据原始候选道路生成。",
            }, None
        if (not isinstance(selected_scene_ids, list) or not selected_scene_ids
                or len(selected_scene_ids) > 5
                or any(not isinstance(item, str) or not item for item in selected_scene_ids)
                or len(set(selected_scene_ids)) != len(selected_scene_ids)):
            return {
                "error": "invalid_scene_clue_ids",
                "message": "条件路线需要一至五个不重复的待核实线索编号。",
            }, None
        pending_ids = {
            item.get("clue_id") for item in (scene_evidence.get("clues") or [])
            if isinstance(item, dict) and item.get("status") in {"pending", "reviewing"}
        }
        if not set(selected_scene_ids) <= pending_ids:
            return {
                "error": "scene_clue_not_in_query",
                "message": "条件路线只能使用本次道路查询返回的待核实线索。",
            }, None
        try:
            from agents.scene_execution import (
                SceneExecutionInputError, build_pending_clue_scenarios,
            )
            from spatial import road_clues

            clues = [road_clues.get_clue(clue_id) for clue_id in selected_scene_ids]
            if any(clue is None for clue in clues):
                raise SceneExecutionInputError("待核实线索已不存在，请重新查询。")
            mode = args.get("mode") or "walk"
            graph = ((ctx or {}).get("_route_graph_snapshot")
                     if isinstance(ctx, dict) else None) or dependencies.ensure_graph()
            if graph is None:
                raise SceneExecutionInputError("校园路网暂时不可用，无法生成条件路线。")
            mode_graph = dependencies.get_routing_index(graph).for_mode(mode).graph
            generated_scene_policy = build_pending_clue_scenarios(
                args, clues, route_graph=mode_graph, mode=mode,
                now_epoch=planning_now,
            )
        except (ValueError, TypeError) as exc:
            return {
                "decision_status": "conditional_policy_not_certified",
                "message": str(exc),
                "scene_evidence_query": scene_evidence,
                "decision_policy": {
                    "method": "pending_scene_evidence_conditional_route",
                    "decision_basis": "scene_evidence_not_safely_mappable",
                },
            }, None
        except Exception as exc:
            logger.exception("读取待核实线索或解析候选道路失败")
            return {
                "error": "scene_evidence_unavailable",
                "message": "待核实线索或候选道路暂时无法读取，未生成条件路线。",
                "failure_type": type(exc).__name__,
            }, None

        scenario_args = deepcopy(args)
        # The pending clue was already queried and compiled above. Keeping the
        # keyword on each branch makes the ordinary route handler ask for
        # clarification again, preventing the conditional planner from routing
        # its own verified hypothetical branches. The frozen evidence remains
        # attached to the shared route context for response provenance.
        scenario_args.pop("scene_query_keyword", None)
        scenario_args["decision_question"] = generated_scene_policy["decision_question"]
        scenario_args["decision_scenarios"] = generated_scene_policy["decision_scenarios"]
        scene_evidence["conditional_execution"] = {
            key: generated_scene_policy[key]
            for key in (
                "source_clue_ids", "source_lineage_ids", "source_labels",
                "evidence_sources", "source_relationships",
                "independence_verified_count", "evidence_scope", "road_name",
                "candidate_edge_ids", "evidence_status", "route_effect",
            )
        }
    elif selected_scene_ids:
        return {
            "error": "scene_clue_not_unverified",
            "message": "本次查询没有待核实线索可用于生成条件路线，请按已核实路况规划。",
        }, None
    elif has_unverified_scene:
        scene_evidence["public_collection_attempted"] = dependencies.scene_collection_attempted(
            ctx, scene_evidence["keyword"],
        )
        return dependencies.scene_evidence_clarification(scene_evidence)

    if (execution_settings is not None and args.get("decision_scenarios") is None
            and generated_scene_policy is None):
        return {
            "error": "conditional_route_evidence_required",
            "decision_status": "conditional_policy_not_certified",
            "message": "条件路线需要具体道路的待核实线索；请先提供道路关键词查询本次线索，或给出明确的开放、封闭和未知情景。",
        }, None

    try:
        question, prepared = counterfactual_planner.prepare_scenarios(scenario_args)
    except counterfactual_planner.ScenarioInputError as exc:
        return {"error": exc.code, "message": str(exc)}, None
    if execution_settings is not None:
        from agents import conditional_execution
        from agents import conditional_tokens
        fallback_label = execution_settings.get("fallback_label")
        if not fallback_label and generated_scene_policy:
            fallback_label = next(
                item["label"] for item in generated_scene_policy["decision_scenarios"]
                if item.get("observation_outcome") == "unknown"
            )
        if not isinstance(fallback_label, str) or not fallback_label.strip():
            return {
                "error": "invalid_execution_policy",
                "message": "自定义条件情景需要明确指定未知或超时时使用的保底情景。",
            }, None
        try:
            conditional_execution.validate_scenario_contract(
                scenario_args, prepared, fallback_label,
            )
        except (ValueError, TypeError) as exc:
            return {"error": "invalid_execution_policy", "message": str(exc)}, None

    scenario_modes = {scenario.get("mode", "walk") for _label, _outcome, scenario in prepared}
    planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                    if isinstance(ctx, dict) else None) or time.time()
    try:
        scenario_departures = [temporal_routing.parse_departure_time(
            scenario.get("departure_time"), now=planning_now,
        ) for _label, _outcome, scenario in prepared]
    except ValueError as exc:
        return {"error": "invalid_departure_time", "message": str(exc)}, None
    if execution_settings is not None and (
            any(not math.isclose(value, scenario_departures[0], abs_tol=1.0)
                for value in scenario_departures)
            or scenario_departures[0] < planning_now - 60
            or scenario_departures[0] > planning_now + 60):
        return {
            "error": "invalid_execution_policy",
            "message": "条件执行首版只支持从当前时刻出发，所有情景必须使用同一出发时刻。",
        }, None
    if any(epoch < planning_now - 60 for epoch in scenario_departures):
        return {
            "error": "past_departure_not_supported",
            "message": "当前路网和天气/交通快照不支持回溯规划过去时刻的路线。",
        }, None
    future_departure = any(epoch > planning_now + 60 for epoch in scenario_departures)
    if isinstance(ctx, dict):
        ctx["_route_plan_now_epoch"] = planning_now
    context, snapshot_error = dependencies.prepare_route_context(
        ctx, route_modes=None if future_departure else scenario_modes,
        include_event_history=True,
        load_current_weather=not future_departure,
    )
    if snapshot_error:
        return snapshot_error, None
    if future_departure:
        context["_route_conditions_snapshot"] = [
            condition for condition in context["_route_conditions_snapshot"]
            if not (isinstance(condition, dict)
                    and isinstance(condition.get("source"), dict)
                    and condition["source"].get("kind") == "amap_live_traffic")
        ]
        context["_route_weather_snapshot"] = {"live": None}
        context["_route_live_traffic_loaded"] = True
        context.pop("_route_live_traffic_summary", None)
        context["_route_condition_version_snapshot"] = list(
            context.get("_route_event_history_snapshot") or []
        )
        if "drive" in scenario_modes:
            context["_route_live_traffic_summary"] = {
                "status": "not_applied_future_departure",
                "source_label": "高德实时交通态势",
                "coverage_note": "当前交通态势不是未来预测，未用于未来出发路线。",
            }
    if scene_evidence:
        context["_route_scene_evidence_query"] = scene_evidence

    evaluated = []
    scenario_contexts = {}
    for label, outcome, scenario_args in prepared:
        scenario_context = dict(context)
        # A counterfactual branch must neither consume nor issue a user's route proof.
        for key in ("_reuse_route_state", "_reuse_expected_state", "_route_proof_identity"):
            scenario_context.pop(key, None)
        result, artifact = dependencies.tool_plan_route(scenario_args, scenario_context)
        route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
        if not isinstance(result, dict):
            return {"error": "decision_scenario_evaluation_failed",
                    "message": "有一种路线解释未能完成核验，本轮没有提交路线。"}, None
        if generated_scene_policy and outcome == "verified_open":
            try:
                from agents.scene_execution import assess_pending_clue_route_window

                mode = scenario_args.get("mode") or "walk"
                graph = context.get("_route_graph_snapshot")
                if graph is None or not isinstance(route, dict):
                    raise ValueError("候选开放路线或冻结路网缺失。")
                mode_graph = dependencies.get_routing_index(graph).for_mode(mode).graph
                weather_snapshot = context.get("_route_weather_snapshot")
                weather_info = (
                    weather_snapshot.get("live")
                    if isinstance(weather_snapshot, dict) else None
                )
                base_conditions = [
                    condition for condition in context.get("_route_conditions_snapshot") or []
                    if not temporal_routing.is_time_window_event(condition)
                ]
                assessment = assess_pending_clue_route_window(
                    generated_scene_policy,
                    route,
                    route_graph=mode_graph,
                    mode=mode,
                    departure_epoch=scenario_departures[0],
                    road_conditions=base_conditions,
                    weather_info=weather_info,
                )
                generated_scene_policy["time_window_assessment"] = assessment
                if isinstance(scene_evidence, dict):
                    conditional_evidence = scene_evidence.get("conditional_execution")
                    if isinstance(conditional_evidence, dict):
                        conditional_evidence["time_window_assessment"] = assessment
            except (KeyError, TypeError, ValueError) as exc:
                return {
                    "decision_status": "conditional_policy_not_certified",
                    "message": (
                        "无法按当前冻结路网和生产估时模型核对待核线索的预计经过时间；"
                        "未提交条件策略，线索仍未核实。"
                    ),
                    "reason": str(exc),
                    "scene_evidence_query": scene_evidence,
                }, None
        evaluated.append({"label": label, "result": result,
                          "route": route if isinstance(route, dict) else None})
        scenario_contexts[label] = scenario_context

    if execution_settings is not None:
        from agents import conditional_execution

        try:
            prefix_durations = dependencies.conditional_prefix_durations(evaluated, scenario_contexts)
            prefix_distance_m = dependencies.conditional_prefix_distance_m(
                evaluated, scenario_contexts,
            )
            policy = conditional_execution.synthesize_policy(
                question=question,
                prepared=prepared,
                evaluated=evaluated,
                fallback_label=fallback_label,
                departure_epoch=scenario_departures[0],
                deadline_epoch=execution_deadline,
                prefix_duration_s=prefix_durations,
                prefix_distance_m=prefix_distance_m,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "error": "conditional_policy_not_certified",
                "decision_status": "conditional_policy_not_certified",
                "message": str(exc),
            }, None
        if generated_scene_policy:
            policy["evidence_basis"] = {
                "status": generated_scene_policy["evidence_status"],
                "clue_ids": generated_scene_policy["source_clue_ids"],
                "source_lineage_ids": generated_scene_policy["source_lineage_ids"],
                "sources": generated_scene_policy["evidence_sources"],
                "source_relationships": generated_scene_policy["source_relationships"],
                "independence_verified_count": generated_scene_policy[
                    "independence_verified_count"
                ],
                "source_labels": generated_scene_policy["source_labels"],
                "road_name": generated_scene_policy["road_name"],
                "candidate_edge_ids": generated_scene_policy["candidate_edge_ids"],
                "scope": generated_scene_policy["evidence_scope"],
                "time_window_assessment": generated_scene_policy.get("time_window_assessment"),
                "automatic_route_effect": False,
            }
        if policy.get("status") != "ready":
            return {
                "decision_status": "conditional_policy_not_certified",
                "message": policy.get("message") or "保底路线未通过截止时间核验，未提交条件策略。",
                "conditional_execution_policy": policy,
                "scenario_results": [
                    counterfactual_planner._route_summary(
                        item["label"], item["result"], item["route"],
                    )
                    for item in evaluated
                ],
            }, None
        fallback_route = deepcopy(next(
            item["route"] for item in evaluated
            if item["label"] == policy["fallback_label"]
        ))
        policy["route_options"] = {
            item["label"]: dependencies.conditional_route_option(item["route"])
            for item in evaluated
        }
        if policy.get("verification_schedule", {}).get("status") in {
            "scheduled", "manual_optional",
        }:
            policy_id = conditional_tokens.new_policy_id()
            fallback_option = policy["route_options"].get(policy["fallback_label"])
            fallback_state = (
                fallback_option.get("route_state")
                if isinstance(fallback_option, dict) else None
            )
            fallback_route_id = (
                fallback_state.get("route_id")
                if isinstance(fallback_state, dict) else None
            )
            proof_identity = context.get("_route_proof_identity")
            expiry = policy["verification_schedule"].get("response_deadline_epoch")
            tokens = {}
            if isinstance(fallback_route_id, str) and fallback_route_id:
                for branch in policy.get("branches", []):
                    outcome = branch.get("observation_outcome")
                    if (outcome not in {"verified_open", "verified_closed"}
                            or branch.get("action") != "select_route"):
                        continue
                    option = policy["route_options"].get(branch.get("route_label"))
                    if not isinstance(option, dict):
                        continue
                    token = conditional_tokens.issue_branch_token(
                        option.get("route_state"), outcome, fallback_route_id,
                        proof_identity=proof_identity,
                        policy_id=policy_id,
                        expires_at_epoch=expiry,
                        evidence_bindings=(
                            generated_scene_policy.get("source_clue_bindings", [])
                            if generated_scene_policy else []
                        ),
                    )
                    if token:
                        tokens[outcome] = token
            if len(tokens) == 2:
                policy["branch_policy_id"] = policy_id
                policy["branch_token_base_route_id"] = fallback_route_id
                policy["branch_tokens"] = tokens
            else:
                # Without an owner-bound server token, in-navigation branch
                # execution is disabled and the already-verified fallback stays active.
                policy["verification_schedule"].update({
                    "status": "budget_exhausted",
                    "reason": "session_bound_route_token_unavailable",
                    "query_budget": 0,
                })
                policy["query_timing"] = "manual_check_unavailable_fallback"
        fallback_route["decision_status"] = "conditional_policy_ready"
        fallback_route["conditional_execution_policy"] = policy
        fallback_route["scenario_results"] = [
            counterfactual_planner._route_summary(
                item["label"], item["result"], item["route"],
            )
            for item in evaluated
        ]
        if scene_evidence:
            fallback_route["scene_evidence_query"] = scene_evidence
        return fallback_route, {
            "route": fallback_route,
            "route_kind": "direct",
            "conditional_execution_policy": policy,
        }

    result, artifact = counterfactual_planner.decide_route(question, evaluated)
    if scene_evidence and isinstance(result, dict):
        result["scene_evidence_query"] = scene_evidence
    return result, artifact
