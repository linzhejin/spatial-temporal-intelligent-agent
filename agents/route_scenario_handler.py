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
                now_epoch=planning_now, deadline_epoch=execution_deadline,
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
        scenario_args["decision_question"] = generated_scene_policy["decision_question"]
        scenario_args["decision_scenarios"] = generated_scene_policy["decision_scenarios"]
        scene_evidence["conditional_execution"] = {
            key: generated_scene_policy[key]
            for key in (
                "source_clue_ids", "source_labels", "road_name",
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

    try:
        question, prepared = counterfactual_planner.prepare_scenarios(scenario_args)
    except counterfactual_planner.ScenarioInputError as exc:
        return {"error": exc.code, "message": str(exc)}, None
    if execution_settings is not None:
        from agents import conditional_execution
        try:
            conditional_execution.validate_scenario_contract(
                scenario_args, prepared, execution_settings.get("fallback_label"),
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
    for label, _outcome, scenario_args in prepared:
        scenario_context = dict(context)
        # A counterfactual branch must neither consume nor issue a user's route proof.
        for key in ("_reuse_route_state", "_reuse_expected_state", "_route_proof_identity"):
            scenario_context.pop(key, None)
        result, artifact = dependencies.tool_plan_route(scenario_args, scenario_context)
        route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
        if not isinstance(result, dict):
            return {"error": "decision_scenario_evaluation_failed",
                    "message": "有一种路线解释未能完成核验，本轮没有提交路线。"}, None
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
                fallback_label=execution_settings["fallback_label"],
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
                "source_labels": generated_scene_policy["source_labels"],
                "road_name": generated_scene_policy["road_name"],
                "candidate_edge_ids": generated_scene_policy["candidate_edge_ids"],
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
            if item["label"] == execution_settings["fallback_label"]
        ))
        policy["route_options"] = {
            item["label"]: dependencies.conditional_route_option(item["route"])
            for item in evaluated
        }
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
