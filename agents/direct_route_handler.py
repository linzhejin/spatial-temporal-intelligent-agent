"""Single-route planning orchestration over an explicit service boundary."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DirectRouteDependencies:
    """Services used by one direct route planning and verification pass."""

    BudgetSearchIncomplete: Any
    RouteNoPathError: Any
    _MAX_ENDPOINT_ACCESS_SNAP_M: Any
    _annotate_live_traffic_route_effects: Any
    _attach_route_state: Any
    _audit_tool_route: Any
    _compute_route_with_condition_snapshot: Any
    _data_version_for_graph: Any
    _endpoint_access_evidence: Any
    _plan_common: Any
    _prepare_route_context: Any
    _query_scene_evidence: Any
    _resolve_endpoint: Any
    _route_payload: Any
    _scene_collection_attempted: Any
    _scene_evidence_clarification: Any
    _strategy_for_args: Any
    _tool_plan_route_scenarios: Any
    active_condition_overview: Any
    compute_route: Any
    current_road_condition_version: Any
    find_poi_ambiguous: Any
    normalize_timings: Any
    route_condition_notices: Any
    route_reuse_module: Any
    temporal_routing: Any


def plan_route(args, ctx, *, dependencies: DirectRouteDependencies):
    if (isinstance(args, dict) and (
            args.get("decision_scenarios") is not None
            or args.get("execution_policy") is not None
    )):
        return dependencies._tool_plan_route_scenarios(args, ctx)
    scene_error, scene_evidence = dependencies._query_scene_evidence(args, ctx)
    if scene_error:
        return scene_error, None
    if scene_evidence and (scene_evidence.get("status") != "adopted_evidence_found"
                          or scene_evidence.get("unverified_clue_count")):
        scene_evidence["public_collection_attempted"] = dependencies._scene_collection_attempted(
            ctx, scene_evidence["keyword"],
        )
        return dependencies._scene_evidence_clarification(scene_evidence)
    planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                    if isinstance(ctx, dict) else None) or time.time()
    try:
        departure_epoch = dependencies.temporal_routing.parse_departure_time(
            args.get("departure_time"), now=planning_now,
        )
    except ValueError as exc:
        return {"error": "invalid_departure_time", "message": str(exc)}, None
    if departure_epoch < planning_now - 60:
        return {
            "error": "past_departure_not_supported",
            "message": "当前路网和天气/交通快照不支持回溯规划过去时刻的路线。",
        }, None
    future_departure = departure_epoch > planning_now + 60
    if isinstance(ctx, dict):
        ctx["_route_plan_now_epoch"] = planning_now
    graph_started = time.perf_counter()
    context, snapshot_error = dependencies._prepare_route_context(
        ctx,
        route_modes=None if future_departure else args.get("mode") or "walk",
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
        if args.get("mode", "walk") == "drive":
            context["_route_live_traffic_summary"] = {
                "status": "not_applied_future_departure",
                "source_label": "高德实时交通态势",
                "coverage_note": "当前交通态势不是未来预测，未用于未来出发路线。",
            }
        if isinstance(ctx, dict):
            ctx["_route_conditions_snapshot"] = context["_route_conditions_snapshot"]
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]
            ctx["_route_live_traffic_loaded"] = True
            ctx["_route_condition_version_snapshot"] = context["_route_condition_version_snapshot"]
            if context.get("_route_live_traffic_summary"):
                ctx["_route_live_traffic_summary"] = context["_route_live_traffic_summary"]
            else:
                ctx.pop("_route_live_traffic_summary", None)
    G, G_mode, mode, weather_info = dependencies._plan_common(args, context)
    common_graph_ms = (time.perf_counter() - graph_started) * 1000
    poi_started = time.perf_counter()
    start_node, start_name, err = dependencies._resolve_endpoint(args.get("start"), G_mode)
    if err:
        return err, None
    end_node, end_name, err = dependencies._resolve_endpoint(args.get("end"), G_mode)
    if err:
        return err, None
    if start_node == end_node:
        return {"error": "same_poi", "message": "起点和终点相同（或距离太近），换个目的地试试"}, None

    end_poi, _ = dependencies.find_poi_ambiguous((args.get("end") or {}).get("name", ""))
    poi_resolution_ms = (time.perf_counter() - poi_started) * 1000
    decision = dependencies._strategy_for_args(args, ctx, end_poi=end_poi)

    temporal_events = [
        event for event in context.get("_route_event_history_snapshot") or []
        if dependencies.temporal_routing.is_time_window_event(event)
        and not event.get("revoked_at")
        and (not event.get("end_time")
             or float(event.get("end_time") or 0) > departure_epoch)
    ]
    reuse_assessment = None
    reuse_state = context.get("_reuse_route_state")
    expected_reuse_state = context.get("_reuse_expected_state")
    if isinstance(reuse_state, dict) and not temporal_events:
        call_matches_state = (
            reuse_state.get("route_kind") == "direct"
            and reuse_state.get("start") == args.get("start")
            and reuse_state.get("end") == args.get("end")
            and reuse_state.get("travel_mode") == mode
            and reuse_state.get("hard_constraints") == (args.get("constraints") or {})
            and reuse_state.get("strategy", {}).get("name") == decision.name
            and expected_reuse_state is not None
        )
        reuse_assessment = (
            dependencies.route_reuse_module.assess_shortest_path_reuse(
                reuse_state,
                G,
                context["_route_conditions_snapshot"],
                expected_state=expected_reuse_state,
                proof_identity=context.get("_route_proof_identity"),
            )
            if call_matches_state else {
                "reuse_path": False, "reason": "route_call_mismatch", "edge_ids": None,
            }
        )

    base_conditions = [
        condition for condition in context["_route_conditions_snapshot"]
        if not dependencies.temporal_routing.is_time_window_event(condition)
    ]
    route_kwargs = {
        "G": G, "start_node": start_node, "end_node": end_node,
        "constraints": args.get("constraints") or {},
        "weights": decision.weights, "mode": mode, "weather_info": weather_info,
        "strategy_name": decision.name, "detour_cap": decision.detour_cap,
        "include_pareto_frontier": args.get("include_pareto_frontier") is True,
        "frontier_detour_cap": args.get("frontier_detour_cap"),
        "use_pareto_decision": args.get("_skip_pareto") is not True,
        "reuse_exact_shortest_edges": (
            reuse_assessment.get("edge_ids")
            if reuse_assessment and reuse_assessment.get("reuse_path") else None
        ),
    }
    try:
        result, effective_conditions, temporal_policy = (
            dependencies.temporal_routing.compute_route_with_temporal_conditions(
                lambda **kwargs: dependencies._compute_route_with_condition_snapshot(
                    dependencies.compute_route, context, kwargs,
                ),
                graph=G, mode=mode, departure_epoch=departure_epoch,
                base_conditions=base_conditions,
                scheduled_conditions=context.get("_route_event_history_snapshot") or [],
                weather_info=weather_info, route_kwargs=route_kwargs,
            )
        )
        context["_route_conditions_snapshot"] = effective_conditions
        temporal_policy["road_event_snapshot_version"] = dependencies.current_road_condition_version(
            context.get("_route_condition_version_snapshot") or effective_conditions
        )
        context["_route_temporal_policy"] = temporal_policy
        context["_route_temporal_active"] = bool(
            temporal_policy.get("applied_edge_event_count")
        )
    except dependencies.temporal_routing.TemporalRouteError as e:
        return {"error": "temporal_route_unresolved", "message": str(e)}, None
    except dependencies.BudgetSearchIncomplete as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    except dependencies.RouteNoPathError as e:
        overview, applied = dependencies.active_condition_overview(G_mode, context["_route_conditions_snapshot"], mode)
        response = {
            "error": "route_not_found", "reason_code": "graph_no_path",
            "message": str(e),
            "road_condition_overview": overview,
            "road_conditions_applied": applied,
            "route_request": {
                "start": {**(args.get("start") or {}), "name": start_name},
                "end": {**(args.get("end") or {}), "name": end_name},
                "travel_mode": mode,
                "strategy": {"name": decision.name},
                "hard_constraints": args.get("constraints") or {},
                "data_version": dependencies._data_version_for_graph(G),
                "road_condition_version": dependencies.current_road_condition_version(
                    context["_route_conditions_snapshot"]
                ),
            },
        }
        # Exact OD evidence is recorded only for isolated synthetic replay.
        if (os.getenv("AGENT_REPLAY_ENABLE_LOCAL") == "1"
                and os.getenv("AGENT_TOOL_TRACE_ENABLED") == "1"
                and os.getenv("FLASK_ENV", "development") != "production"):
            constraints = args.get("constraints") or {}
            avoid_steps = constraints.get("avoid_steps", False)
            if isinstance(avoid_steps, bool):
                request = {"start_node": int(start_node), "end_node": int(end_node),
                           "mode": mode, "avoid_steps": avoid_steps}
                encoded = json.dumps(request, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")
                response["request_digest"] = hashlib.sha256(encoded).hexdigest()
        return response, None
    except ValueError as e:
        return {"error": "route_not_found", "message": str(e)}, None

    payload = dependencies._route_payload(G, result, start_name, end_name, mode)
    from agents.result_maintenance import weather_input_fingerprint
    payload["weather_input_sha256"] = weather_input_fingerprint(weather_info)
    payload["timings_ms"]["graph_prepare"] = round(
        payload["timings_ms"]["graph_prepare"] + common_graph_ms, 3
    )
    payload["timings_ms"]["poi_resolution"] = round(poi_resolution_ms, 3)
    payload["timings_ms"] = dependencies.normalize_timings(payload["timings_ms"])
    payload["strategy"] = decision.as_dict()
    if scene_evidence:
        payload["scene_evidence_query"] = scene_evidence
    payload["endpoint_access"] = {
        "start": dependencies._endpoint_access_evidence(args.get("start"), start_node, G_mode, mode),
        "end": dependencies._endpoint_access_evidence(args.get("end"), end_node, G_mode, mode),
        "max_snap_m": dependencies._MAX_ENDPOINT_ACCESS_SNAP_M,
    }
    dependencies._attach_route_state(
        payload, "direct", args, context, G, decision,
        args["start"], args["end"], travel_mode=mode,
    )
    verification_error = dependencies._audit_tool_route(
        G, payload, context, [start_node, end_node], "direct",
    )
    if verification_error:
        return verification_error, None
    # The verification above checks the exact projected conditions used for
    # this route.  The public state must instead track the published event
    # registry so later event polling and replan compare like with like.
    registry_version = context["_route_registry_version"]
    payload["route_state"]["road_condition_version"] = registry_version
    payload["evidence"]["road_condition_version"] = registry_version
    payload["route_verification"]["event_registry_version"] = registry_version
    payload["route_events"], _, payload["road_condition_overview"] = dependencies.route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    departure_conditions = dependencies.temporal_routing.conditions_active_at(
        context.get("_route_event_history_snapshot") or [], departure_epoch,
    )
    departure_conditions.extend(
        condition for condition in base_conditions
        if isinstance(condition, dict)
        and isinstance(condition.get("source"), dict)
        and condition["source"].get("kind") == "amap_live_traffic"
    )
    departure_overview, _ = dependencies.active_condition_overview(
        G_mode, departure_conditions, mode,
    )
    overview_by_id = {
        str(item.get("id")): item
        for item in [*departure_overview, *payload["road_condition_overview"]]
        if item.get("id") is not None
    }
    payload["road_condition_overview"] = list(overview_by_id.values())
    temporal_policy["event_overview_scope"] = "计划出发时有效事件与实际路线时间窗约束的并集"
    dependencies._annotate_live_traffic_route_effects(payload)
    if reuse_assessment is not None:
        payload["execution_optimization"] = {
            "method": ("certified_exact_shortest_path_reuse"
                       if reuse_assessment.get("reuse_path") else "full_shortest_search"),
            "path_reused": bool(reuse_assessment.get("reuse_path")),
            "reason": reuse_assessment.get("reason"),
            "edge_change_set": reuse_assessment.get("change_set"),
            "event_change_set": reuse_assessment.get("event_change_set"),
            "dijkstra_runs": result.get("dijkstra_runs"),
            "reverified": True,
        }
    if isinstance(payload.get("route_state"), dict):
        if (not context.get("_route_temporal_active")
                and dependencies.current_road_condition_version(context["_route_conditions_snapshot"])
                == registry_version):
            proof_identity = context.get("_route_proof_identity")
            if reuse_assessment and reuse_assessment.get("reuse_path"):
                proof_identity = reuse_assessment["proof_identity"]
            elif isinstance(reuse_state, dict) and (reuse_state.get("reuse_certificate") or {}).get("task_id"):
                # A rejected task handle must not silently become an unbound proof.
                proof_identity = None
            payload["route_state"] = dependencies.route_reuse_module.issue_shortest_path_reuse_certificate(
                payload["route_state"], payload, G,
                context["_route_conditions_snapshot"], verified=True,
                proof_identity=proof_identity,
            )
    payload["temporal_routing"] = temporal_policy
    return payload, {"route": payload}
