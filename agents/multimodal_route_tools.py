"""Multimodal route assembly and cross-mode transfer verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MultimodalRouteDependencies:
    """Route, coordinate and verification services for multimodal planning."""

    BudgetSearchIncomplete: Any
    _MAX_ENDPOINT_ACCESS_SNAP_M: Any
    _annotate_live_traffic_route_effects: Any
    _attach_route_state: Any
    _audit_segment_geometry: Any
    _build_steps_gcj: Any
    _coords_wgs_to_gcj: Any
    _duration_snapshot: Any
    _endpoint_access_evidence: Any
    _merge_display_geometry_check: Any
    _merge_leg_steps: Any
    _path_to_coords: Any
    _pois_along_route: Any
    _prepare_route_context: Any
    _resolve_endpoint: Any
    _route_payload: Any
    _snap_evidence_for_wgs: Any
    _snap_wgs_to_network: Any
    _strategy_for_args: Any
    _unverified_transfer_gap_m: Any
    _verification_failure_message: Any
    compute_budgeted_multimodal_route: Any
    compute_route: Any
    compute_via_route: Any
    get_node_coords: Any
    get_routing_index: Any
    path_environment_summary: Any
    positive_budget: Any
    route_condition_notices: Any
    verify_segmented_route_result: Any


def _apply_multimodal_budget_fallback(graph, segments, fallback, *, detour_cap, dependencies: MultimodalRouteDependencies):
    selected_legs = fallback.get("legs") if isinstance(fallback, dict) else None
    if not isinstance(selected_legs, list) or len(selected_legs) != len(segments):
        raise ValueError("多方式整程预算搜索返回的路段数量与实际行程不一致")
    for segment, selected in zip(segments, selected_legs):
        route = segment["route"]
        mode = segment["mode"]
        nodes = selected["nodes"]
        edges = selected["edges"]
        shortest_edges = route.get("shortest_edge_ids") or []
        denominator = max(len(edges), len(shortest_edges))
        greenery_summary = dependencies.path_environment_summary(graph, nodes, edges)
        route.update({
            "recommended": dependencies._coords_wgs_to_gcj(dependencies._path_to_coords(graph, nodes, edges)),
            "recommended_edge_ids": edges,
            "recommended_length_m": selected["distance_m"],
            "distance_m": selected["distance_m"],
            "duration_min": selected["duration_min"],
            "steps": dependencies._build_steps_gcj(
                graph, nodes, mode, end_name=route.get("end_name", ""),
                route_edges=edges,
            ),
            "pois": dependencies._pois_along_route(graph, nodes),
            "overlap_rate": (len(set(edges) & set(shortest_edges)) / denominator
                             if denominator else 1.0),
            "slope_avg_recommended": selected["slope_avg_recommended"],
            "scenery_avg_recommended": selected["scenery_avg_recommended"],
            "greenery_level_avg_recommended": greenery_summary["greenery_level_avg"],
            "greenery_ndvi_avg_recommended": greenery_summary["greenery_ndvi_avg"],
            "greenery_coverage_recommended": greenery_summary["greenery_coverage"],
            "degraded": selected["degraded"],
            "hard_budget_fallback": True,
            "length_capped": (
                selected["distance_m"]
                > float(route.get("shortest_length_m") or 0)
                * max(1.0, float(detour_cap)) + 0.15
            ),
        })

def _refresh_multimodal_composites(legs_payload, *, dependencies: MultimodalRouteDependencies):
    for composite in legs_payload:
        sublegs = composite.get("legs")
        if not isinstance(sublegs, list):
            continue
        composite["recommended"] = [
            coordinate for subleg in sublegs for coordinate in subleg["recommended"]
        ]
        composite["recommended_edge_ids"] = [
            edge for subleg in sublegs for edge in subleg["recommended_edge_ids"]
        ]
        composite["steps"] = dependencies._merge_leg_steps(sublegs)
        composite["recommended_length_m"] = round(sum(
            subleg["recommended_length_m"] for subleg in sublegs
        ), 1)
        composite["distance_m"] = composite["recommended_length_m"]
        composite["duration_min"] = round(sum(
            subleg["duration_min"] for subleg in sublegs
        ), 1)
        total_length = sum(float(subleg.get("recommended_length_m") or 0) for subleg in sublegs)
        for target, source in (
            ("greenery_level_avg_recommended", "greenery_level_avg_recommended"),
            ("greenery_ndvi_avg_recommended", "greenery_ndvi_avg_recommended"),
        ):
            known_length = sum(
                float(subleg.get("recommended_length_m") or 0)
                * float(subleg.get("greenery_coverage_recommended") or 0)
                for subleg in sublegs if subleg.get(source) is not None
            )
            weighted_value = sum(
                float(subleg[source])
                * float(subleg.get("recommended_length_m") or 0)
                * float(subleg.get("greenery_coverage_recommended") or 0)
                for subleg in sublegs if subleg.get(source) is not None
            )
            composite[target] = weighted_value / known_length if known_length else None
        composite["greenery_coverage_recommended"] = (
            sum(
                float(subleg.get("recommended_length_m") or 0)
                * float(subleg.get("greenery_coverage_recommended") or 0)
                for subleg in sublegs
            ) / total_length if total_length else 0.0
        )
        composite["pois"] = [poi for subleg in sublegs for poi in subleg.get("pois", [])]
        composite["budget_fallback"] = True

def _plan_multimodal_leg(
    args, leg, index, G, conditions, weather_info, decision,
    previous_node, previous_name, start_access, *, dependencies: MultimodalRouteDependencies,
):
    mode = leg.get("mode") or "walk"
    if mode not in ("walk", "bike", "drive"):
        mode = "walk"
    end_ref = leg.get("end")
    if not isinstance(end_ref, dict):
        return None, {
            "error": "invalid_leg_end",
            "message": f"第 {index + 1} 段终点格式不正确",
        }

    G_mode = dependencies.get_routing_index(G).for_mode(mode).graph
    end_node, end_name, error = dependencies._resolve_endpoint(end_ref, G_mode)
    if error:
        return None, error
    end_access = dependencies._endpoint_access_evidence(end_ref, end_node, G_mode, mode)
    leg_start_access = start_access if index == 0 else None
    incoming_node = previous_node
    if previous_node not in G_mode:
        try:
            prev_lng, prev_lat = dependencies.get_node_coords(G, previous_node)
            previous_node, leg_start_access, transfer_error = dependencies._snap_wgs_to_network(
                prev_lng, prev_lat, G_mode, f"第 {index + 1} 段换乘起点",
            )
            if transfer_error:
                return None, {
                    **transfer_error,
                    "message": f"第 {index + 1} 段换乘点无法可靠接入当前出行方式的道路："
                               f"{transfer_error['message']}",
                }
        except Exception:
            return None, {
                "error": "leg_start_unreachable",
                "message": f"第 {index + 1} 段起点在 {mode} 模式下无可达节点附近，"
                           "可调整换乘点位置",
            }
    elif index > 0:
        prev_lng, prev_lat = dependencies.get_node_coords(G_mode, previous_node)
        leg_start_access = dependencies._snap_evidence_for_wgs(
            prev_lng, prev_lat, f"第 {index + 1} 段换乘起点", previous_node, G_mode,
        )

    transfer_gap_m = dependencies._unverified_transfer_gap_m(G, incoming_node, previous_node)
    if index > 0 and transfer_gap_m > 3:
        return None, {
            "error": "transfer_unverified",
            "message": f"第 {index + 1} 段换乘点相隔约 {transfer_gap_m:.0f} 米，"
                       "缺少可核对的接驳道路；请调整换乘点。",
            "transfer_gap_m": round(transfer_gap_m, 1),
        }
    if previous_node == end_node:
        return None, {
            "error": "same_poi",
            "message": f"第 {index + 1} 段起终点相同，可省略该段",
        }

    via_name = (leg.get("via_name") or "").strip()
    via_access = None
    try:
        if via_name:
            via_node, via_display, error = dependencies._resolve_endpoint({"name": via_name}, G_mode)
            if error:
                return None, error
            via_access = dependencies._endpoint_access_evidence(
                {"name": via_display, "type": "poi"}, via_node, G_mode, mode,
            )
            result = dependencies.compute_via_route(
                G, previous_node, via_node, end_node,
                constraints=args.get("constraints") or {},
                weights=decision.weights, mode=mode, road_conditions=conditions,
                weather_info=weather_info, strategy_name=decision.name,
                detour_cap=decision.detour_cap,
            )
            leg1 = dependencies._route_payload(G, result["leg1"], previous_name, via_display, mode)
            leg2 = dependencies._route_payload(G, result["leg2"], via_display, end_name, mode)
            leg_payload = {
                "via": {"name": via_display},
                "legs": [leg1, leg2],
                "recommended": leg1["recommended"] + leg2["recommended"],
                "recommended_edge_ids": (
                    leg1["recommended_edge_ids"] + leg2["recommended_edge_ids"]
                ),
                "steps": dependencies._merge_leg_steps([leg1, leg2]),
                "recommended_length_m": result["total_length_m"],
                "distance_m": result["total_length_m"],
                "duration_min": round(leg1["duration_min"] + leg2["duration_min"], 1),
                "mode": mode,
                "pois": leg1["pois"] + leg2["pois"],
            }
            verification_segments = [
                {"route": leg1, "start_node": previous_node,
                 "end_node": via_node, "mode": mode},
                {"route": leg2, "start_node": via_node,
                 "end_node": end_node, "mode": mode},
            ]
        else:
            result = dependencies.compute_route(
                G=G, start_node=previous_node, end_node=end_node,
                constraints=args.get("constraints") or {},
                weights=decision.weights, mode=mode, road_conditions=conditions,
                weather_info=weather_info, strategy_name=decision.name,
                detour_cap=decision.detour_cap,
            )
            leg_payload = dependencies._route_payload(G, result, previous_name, end_name, mode)
            verification_segments = [{
                "route": leg_payload, "start_node": previous_node,
                "end_node": end_node, "mode": mode,
            }]
    except dependencies.BudgetSearchIncomplete as error:
        return None, {
            "error": "route_search_incomplete",
            "message": f"第 {index + 1} 段预算搜索尚未完成：{error}",
        }
    except ValueError as error:
        return None, {
            "error": "route_not_found",
            "message": f"第 {index + 1} 段（{mode}：{previous_name}→{end_name}）不可达：{error}",
        }

    leg_payload["endpoint_access"] = {
        "start": leg_start_access,
        "end": end_access,
        "via": via_access,
        "max_snap_m": dependencies._MAX_ENDPOINT_ACCESS_SNAP_M,
    }
    return {
        "payload": leg_payload,
        "end_node": end_node,
        "end_name": end_name,
        "verification_segments": verification_segments,
    }, None

def _tool_plan_multimodal_route(args, ctx, *, dependencies: MultimodalRouteDependencies):
    """分段换乘路径：用户显式给每段 mode + end，按顺序拼接。

    schema: start + legs: array[{mode, end, via_name?}]。
    第 N 段终点自动作为第 N+1 段起点（节点重新吸附到对应 mode 的 G_mode）。
    每段独立 compute_route，最后合并 legs/recommended/steps/duration_min。
    """
    legs_in = args.get("legs") or []
    if not isinstance(legs_in, list) or len(legs_in) < 2:
        return {"error": "invalid_legs",
                "message": "至少需要 2 段换乘信息（每段含 mode 和 end）"}, None
    if len(legs_in) > 4:
        return {"error": "too_many_legs",
                "message": "换乘段数过多（最多 4 段），可拆成多次规划"}, None

    context, snapshot_error = dependencies._prepare_route_context(
        ctx, route_modes=[leg.get("mode", "walk") for leg in legs_in if isinstance(leg, dict)],
    )
    if snapshot_error:
        return snapshot_error, None
    G = context["_route_graph_snapshot"]
    snap = context.get("_route_weather_snapshot")
    weather_info = snap.get("live") if snap else None
    conditions = context["_route_conditions_snapshot"]

    # 起点（按第一段 mode 吸附）
    first_mode = legs_in[0].get("mode") or "walk"
    if first_mode not in ("walk", "bike", "drive"):
        first_mode = "walk"
    G_first = dependencies.get_routing_index(G).for_mode(first_mode).graph
    start_node, start_name, err = dependencies._resolve_endpoint(args.get("start"), G_first)
    if err:
        return err, None
    start_access = dependencies._endpoint_access_evidence(args.get("start"), start_node, G_first, first_mode)

    decision = dependencies._strategy_for_args(args, ctx)
    legs_payload = []
    prev_node = start_node
    prev_name = start_name
    cumulative_len = 0.0
    cumulative_dur = 0.0
    recommended_all = []
    pois_all = []
    verification_segments = []

    for idx, leg in enumerate(legs_in):
        planned_leg, error = _plan_multimodal_leg(
            args, leg, idx, G, conditions, weather_info, decision,
            prev_node, prev_name, start_access, dependencies=dependencies,
        )
        if error:
            return error, None
        leg_payload = planned_leg["payload"]
        legs_payload.append(leg_payload)
        cumulative_len += float(leg_payload["recommended_length_m"] or 0)
        cumulative_dur += float(leg_payload["duration_min"] or 0)
        recommended_all += leg_payload["recommended"]
        pois_all += leg_payload.get("pois") or []
        verification_segments.extend(planned_leg["verification_segments"])
        prev_node = planned_leg["end_node"]
        prev_name = planned_leg["end_name"]

    route_constraints = args.get("constraints") or {}
    try:
        multimodal_max_distance = dependencies.positive_budget(route_constraints, "max_distance_m")
        multimodal_max_duration = dependencies.positive_budget(route_constraints, "max_duration_s")
    except ValueError:
        return {"error": "invalid_constraints",
                "message": "多方式行程的距离或时间上限无效。"}, None
    current_total_distance = round(sum(
        segment["route"].get("recommended_length_m", 0)
        for segment in verification_segments
    ), 1)
    current_total_duration = round(sum(
        segment["route"].get("duration_min", 0)
        for segment in verification_segments
    ), 1)
    budget_fallback = False
    budget_search_ms = None
    exceeds_trip_budget = (
        (multimodal_max_distance is not None
         and current_total_distance > multimodal_max_distance + 0.15)
        or (multimodal_max_duration is not None
            and current_total_duration * 60 > multimodal_max_duration + 3)
    )
    if exceeds_trip_budget:
        try:
            fallback = dependencies.compute_budgeted_multimodal_route(
                G, verification_segments, constraints=route_constraints,
                weights=decision.weights, road_conditions=conditions,
                weather_info=weather_info, strategy_name=decision.name,
            )
        except dependencies.BudgetSearchIncomplete as exc:
            return {"error": "route_search_incomplete",
                    "message": f"多方式整程预算搜索尚未完成：{exc}"}, None
        if fallback is None:
            return {
                "error": "route_budget_infeasible",
                "message": "各段分别可达，但找不到同时满足整程距离或时间上限的换乘路线。请放宽上限或调整换乘点。",
            }, None
        try:
            _apply_multimodal_budget_fallback(
                G, verification_segments, fallback,
                detour_cap=decision.detour_cap, dependencies=dependencies,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": "route_search_incomplete",
                    "message": f"多方式预算路线无法安全转换为展示路线：{exc}"}, None
        _refresh_multimodal_composites(legs_payload, dependencies=dependencies)
        cumulative_len = sum(
            leg["recommended_length_m"] for leg in legs_payload
        )
        cumulative_dur = sum(leg["duration_min"] for leg in legs_payload)
        recommended_all = [
            coordinate for leg in legs_payload for coordinate in leg["recommended"]
        ]
        pois_all = [poi for leg in legs_payload for poi in leg.get("pois", [])]
        budget_fallback = True
        budget_search_ms = fallback.get("search_ms")

    # 合并多段 steps（_merge_leg_steps 已处理跨段 arrive→via 转换）
    merged_steps = dependencies._merge_leg_steps(legs_payload)

    payload = {
        "legs": legs_payload,
        "start_name": start_name,
        "end_name": prev_name,
        "recommended": recommended_all,
        "recommended_edge_ids": [
            edge for leg in legs_payload for edge in leg["recommended_edge_ids"]
        ],
        "steps": merged_steps,
        "recommended_length_m": round(cumulative_len, 1),
        "distance_m": round(cumulative_len, 1),
        "duration_min": round(cumulative_dur, 1),
        "budget_fallback": budget_fallback,
        "budget_search_ms": budget_search_ms,
        # 整体 mode 用第一段（前端默认渲染色），每段 mode 在 legs[].mode 里
        "mode": legs_payload[0]["mode"],
        "strategy": decision.as_dict(),
        "pois": pois_all,
        "endpoint_access": {
            "start": start_access,
            "legs": [leg.get("endpoint_access") for leg in legs_payload],
            "max_snap_m": dependencies._MAX_ENDPOINT_ACCESS_SNAP_M,
        },
    }
    state_legs = [
        {
            "end": leg.get("end"),
            "travel_mode": leg.get("mode") or "walk",
            **({"via": {"name": leg["via_name"], "type": "poi"}}
               if leg.get("via_name") else {}),
        }
        for leg in legs_in
    ]
    dependencies._attach_route_state(
        payload, "multimodal", args, context, G, decision,
        args["start"], legs_in[-1]["end"], legs=state_legs,
        travel_mode=legs_payload[0]["mode"],
    )
    report = dependencies.verify_segmented_route_result(
        G, payload, road_conditions=context.get("_route_conditions_snapshot"),
        expected_kind="multimodal", segments=verification_segments,
        duration_context_available=dependencies._duration_snapshot(context)[0],
        weather_info=dependencies._duration_snapshot(context)[1],
        task_revision=context.get("task_revision"),
    )
    if report["status"] != "pass":
        return {"error": "route_verification_unknown" if report["status"] == "unknown"
                else "route_verification_failed",
                "message": dependencies._verification_failure_message(
                    report, "换乘路线的实际道路、出行方式或显示线无法核对，本次不展示路线。",
                ),
                "route_verification": report}, None
    geometry_error = dependencies._audit_segment_geometry(G, verification_segments)
    if geometry_error:
        dependencies._merge_display_geometry_check(report, geometry_error)
        return {"error": "route_verification_unknown" if geometry_error["status"] == "unknown"
                else "route_verification_failed",
                "message": "换乘路线画线与实际选用道路不一致，本次不展示路线。",
                "route_verification": report}, None
    dependencies._merge_display_geometry_check(report)
    payload["route_verification"] = report
    # Each segment has its own mode. A walk-only event must not be presented as
    # affecting a bike segment, even when both use the same physical road.
    all_notices, by_id, overview_by_id = [], {}, {}
    for index, leg in enumerate(legs_payload, start=1):
        leg_mode = leg["mode"]
        leg["route_events"], leg["road_conditions_applied"], leg["road_condition_overview"] = dependencies.route_condition_notices(
            dependencies.get_routing_index(G).for_mode(leg_mode).graph, conditions, leg_mode,
            leg["recommended_edge_ids"],
            include_overview=True,
        )
        for event in leg["road_condition_overview"]:
            key = event.get("id")
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                key = (event.get("name"), event.get("road_name"), event.get("action"))
            if key not in overview_by_id:
                overview_by_id[key] = {**event, "travel_modes": []}
            if leg_mode not in overview_by_id[key]["travel_modes"]:
                overview_by_id[key]["travel_modes"].append(leg_mode)
        for notice in leg["route_events"]:
            identifier = notice.get("id")
            merged = by_id.get(identifier) if identifier is not None else None
            if merged is None:
                merged = {**notice, "travel_modes": [], "leg_indices": []}
                all_notices.append(merged)
                if identifier is not None:
                    by_id[identifier] = merged
            if leg_mode not in merged["travel_modes"]:
                merged["travel_modes"].append(leg_mode)
            merged["leg_indices"].append(index)
    payload["route_events"] = all_notices
    dependencies._annotate_live_traffic_route_effects(payload)
    payload["road_condition_overview"] = list(overview_by_id.values())
    payload["road_conditions_applied"] = len(overview_by_id)
    payload["road_condition_scope"] = "multi_mode"
    return payload, {"route": payload, "route_kind": "multimodal"}
