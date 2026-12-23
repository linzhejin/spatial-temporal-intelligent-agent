"""Ordered via-point parsing, resolution and route execution."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViaRouteDependencies:
    """Services required to resolve via points and verify a multi-leg route."""

    ACTIVITY_LABELS: Any
    ACTIVITY_SUBCATEGORIES: Any
    BudgetSearchIncomplete: Any
    RoadConditionsUnavailableError: Any
    _MAX_ENDPOINT_ACCESS_SNAP_M: Any
    _annotate_live_traffic_route_effects: Any
    _apply_ordered_budget_fallback: Any
    _attach_route_state: Any
    _audit_tool_route: Any
    _endpoint_access_evidence: Any
    _merge_leg_steps: Any
    _plan_common: Any
    _poi_public: Any
    _prepare_route_context: Any
    _resolve_endpoint: Any
    _route_payload: Any
    _search_poi_categories: Any
    _snap_evidence_for_wgs: Any
    _snap_wgs_to_network: Any
    _strategy_for_args: Any
    apply_conditions_to_graph: Any
    compute_budgeted_ordered_route: Any
    compute_route: Any
    find_poi_ambiguous: Any
    gcj02_to_wgs84: Any
    load_pois: Any
    positive_budget: Any
    rank_via_candidates: Any
    route_condition_notices: Any
    max_via_points: Any


def _normalize_via_route_request(args, *, dependencies: ViaRouteDependencies):
    requested_points = args.get("via_points")
    via_name = (args.get("via_name") or "").strip()
    via_sub = (args.get("via_subcategory") or "").strip()
    via_activity = (args.get("via_activity") or "").strip()
    if not via_activity and via_sub in dependencies.ACTIVITY_LABELS:
        via_activity, via_sub = via_sub, ""
    via_coord = args.get("via_coord")
    has_single_via = bool(via_name or via_sub or via_activity or via_coord)

    if requested_points is not None and has_single_via:
        return None, {
            "error": "conflicting_via_arguments",
            "message": "多个途经点 via_points 不能与单个途经点参数同时使用",
        }
    if requested_points is not None and (
        not isinstance(requested_points, list)
        or not requested_points
        or len(requested_points) > dependencies.max_via_points
    ):
        return None, {
            "error": "invalid_via_points",
            "message": f"途经点需按顺序提供 1 到 {dependencies.max_via_points} 个地点或坐标",
        }
    if requested_points is None and not has_single_via:
        return None, {
            "error": "missing_via",
            "message": "缺少途经点：请用 via_name、via_subcategory、via_activity 或 via_coord 指定",
        }
    return {
        "points": requested_points,
        "name": via_name,
        "subcategory": via_sub,
        "activity": via_activity,
        "coord": via_coord,
    }, None

def _resolve_ordered_via_entries(requested_points, G_mode, mode, *, dependencies: ViaRouteDependencies):
    via_entries = []
    for idx, ref in enumerate(requested_points, start=1):
        if not isinstance(ref, dict):
            return None, {
                "error": "invalid_via_points",
                "message": f"第 {idx} 个途经点格式无效，请提供地点名或坐标",
            }
        if ref.get("type") == "coord":
            coords = ref.get("coordinates") or ref
            try:
                lng, lat = float(coords.get("lng")), float(coords.get("lat"))
            except (AttributeError, TypeError, ValueError):
                return None, {
                    "error": "via_coord_invalid",
                    "message": f"第 {idx} 个途经点缺少有效的 WGS-84 坐标",
                }
            if not (
                math.isfinite(lng)
                and math.isfinite(lat)
                and -180 <= lng <= 180
                and -90 <= lat <= 90
            ):
                return None, {
                    "error": "via_coord_invalid",
                    "message": f"第 {idx} 个途经点坐标超出有效范围",
                }
            ref = {**ref, "coordinates": {"lng": lng, "lat": lat}}

        node, display, err = dependencies._resolve_endpoint(ref, G_mode)
        if err:
            return None, {
                **err,
                "message": f"第 {idx} 个途经点无法解析：{err.get('message', '地点无效')}",
            }
        via_info = {"name": display}
        normalized_ref = {"name": display, "type": "poi"}
        if ref.get("type") == "coord":
            coords = ref.get("coordinates") or ref
            normalized_coords = {"lng": float(coords["lng"]), "lat": float(coords["lat"])}
            via_info["coordinates"] = normalized_coords
            normalized_ref = {
                "name": display,
                "type": "coord",
                "coordinates": normalized_coords,
            }
        else:
            poi = (
                next((item for item in dependencies.load_pois() if item.get("id") == ref.get("poi_id")), None)
                if ref.get("poi_id")
                else dependencies.find_poi_ambiguous(display)[0]
            )
            if poi:
                via_info = dependencies._poi_public(poi)
            if ref.get("poi_id"):
                normalized_ref["poi_id"] = ref["poi_id"]
        access_evidence = dependencies._endpoint_access_evidence(ref, node, G_mode, mode)
        via_entries.append({
            "node": node,
            "name": display,
            "info": via_info,
            "ref": normalized_ref,
            "access": access_evidence,
        })
    return via_entries, None

def _resolve_coordinate_via_entry(via_coord, G_mode, *, dependencies: ViaRouteDependencies):
    try:
        via_lng = float(via_coord.get("lng"))
        via_lat = float(via_coord.get("lat"))
        via_display = "地图途经点"
        via_node, via_access, error = dependencies._snap_wgs_to_network(
            via_lng, via_lat, G_mode, via_display,
        )
        if error:
            return None, error
        return {
            "node": via_node,
            "name": via_display,
            "info": {"name": via_display},
            "ref": {
                "name": via_display,
                "type": "coord",
                "coordinates": {"lng": via_lng, "lat": via_lat},
            },
            "access": via_access,
        }, None
    except (TypeError, ValueError, RuntimeError) as error:
        return None, {"error": "via_coord_invalid", "message": f"途经点坐标无效: {error}"}

def _resolve_named_via_entry(via_name, G_mode, mode, *, dependencies: ViaRouteDependencies):
    via_node, via_display, error = dependencies._resolve_endpoint({"name": via_name}, G_mode)
    if error:
        return None, error
    via_poi, _ = dependencies.find_poi_ambiguous(via_name)
    via_info = dependencies._poi_public(via_poi) if via_poi else {"name": via_display}
    via_ref = {"name": via_display, "type": "poi"}
    via_access = dependencies._endpoint_access_evidence(via_ref, via_node, G_mode, mode)
    return {
        "node": via_node,
        "name": via_display,
        "info": via_info,
        "ref": via_ref,
        "access": via_access,
    }, None

def _select_category_via_entry(
    via_activity, via_sub, args, context, G_mode, mode, start_node, end_node,
    *, dependencies: ViaRouteDependencies,
):
    via_activities = [via_activity] if via_activity else None
    via_categories = (
        list(dependencies.ACTIVITY_SUBCATEGORIES.get(via_activity, ())) if via_activity else [via_sub]
    )
    via_type = "sports" if via_activity in {
        "basketball", "badminton", "table_tennis", "football", "volleyball",
        "tennis", "running", "fitness", "swimming",
    } else None
    candidates = dependencies._search_poi_categories(
        via_categories, via_type, "", None, True, activities=via_activities,
    )
    if not candidates:
        label = dependencies.ACTIVITY_LABELS.get(via_activity, via_sub)
        return None, None, {
            "error": "no_via_candidates",
            "message": f"校园主数据中没有找到「{label}」途经地点",
        }

    constraints = args.get("constraints") or {}
    if not isinstance(constraints, dict):
        return None, None, {
            "error": "invalid_constraints", "message": "通行约束格式不正确",
        }
    try:
        via_graph, _, _, _ = dependencies.apply_conditions_to_graph(
            G_mode, context["_route_conditions_snapshot"], mode, strict=True,
        )
    except dependencies.RoadConditionsUnavailableError:
        logger.exception("路况事件无法匹配当前路网，拒绝选择途经地点")
        return None, None, {
            "error": "road_conditions_unavailable",
            "message": "当前管制信息无法与路网对应，途经地点暂不可核实。",
        }
    from spatial.routing import _filter_by_constraints

    via_graph, _, _ = _filter_by_constraints(via_graph, constraints)
    poi_nodes = []
    for poi in candidates:
        try:
            lng_wgs, lat_wgs = dependencies.gcj02_to_wgs84(poi["lon"], poi["lat"])
            node, access, snap_error = dependencies._snap_wgs_to_network(
                lng_wgs, lat_wgs, via_graph, poi.get("name", "途经地点"),
            )
            if not snap_error:
                enriched = dict(poi)
                enriched["_endpoint_access"] = access
                poi_nodes.append((enriched, node))
        except Exception:
            continue

    on_the_way, off_the_way = dependencies.rank_via_candidates(
        via_graph, start_node, end_node, poi_nodes, mode=mode,
    )
    if not on_the_way:
        return None, None, {
            "error": "no_on_the_way_via",
            "message": "顺路范围内没有合适的途经点（绕行比都超过 1.5），"
                       "可以放弃途经直接规划，或让用户在以下相对近的候选中选择",
            "off_the_way": [
                {"poi": dependencies._poi_public(poi), "detour_ratio": ratio,
                 "endpoint_access": poi.get("_endpoint_access")}
                for poi, _, ratio in off_the_way[:3]
            ],
        }
    via_poi, via_node, detour_ratio = on_the_way[0]
    via_display = via_poi["name"]
    via_access = via_poi.get("_endpoint_access") or dependencies._snap_evidence_for_wgs(
        *dependencies.gcj02_to_wgs84(via_poi["lon"], via_poi["lat"]), via_display, via_node, G_mode,
    )
    return {
        "node": via_node,
        "name": via_display,
        "info": dependencies._poi_public(via_poi),
        "ref": {"name": via_display, "type": "poi"},
        "access": via_access,
    }, detour_ratio, None

def _resolve_via_route_entries(args, context, G_mode, mode, start_node, end_node, *, dependencies: ViaRouteDependencies):
    request, error = _normalize_via_route_request(args, dependencies=dependencies)
    if error:
        return None, None, error
    if request["points"] is not None:
        entries, error = _resolve_ordered_via_entries(request["points"], G_mode, mode, dependencies=dependencies)
        return entries, None, error
    if request["coord"]:
        entry, error = _resolve_coordinate_via_entry(request["coord"], G_mode, dependencies=dependencies)
        return ([entry] if entry else None), None, error
    if request["name"]:
        entry, error = _resolve_named_via_entry(request["name"], G_mode, mode, dependencies=dependencies)
        return ([entry] if entry else None), None, error
    entry, detour_ratio, error = _select_category_via_entry(
        request["activity"], request["subcategory"], args, context, G_mode, mode,
        start_node, end_node, dependencies=dependencies,
    )
    return ([entry] if entry else None), detour_ratio, error

def _tool_plan_via_route(args, ctx, *, dependencies: ViaRouteDependencies):
    context, snapshot_error = dependencies._prepare_route_context(
        ctx, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None
    G, G_mode, mode, weather_info = dependencies._plan_common(args, context)
    start_node, start_name, err = dependencies._resolve_endpoint(args.get("start"), G_mode)
    if err:
        return err, None
    end_node, end_name, err = dependencies._resolve_endpoint(args.get("end"), G_mode)
    if err:
        return err, None

    via_entries, detour_ratio, via_error = _resolve_via_route_entries(
        args, context, G_mode, mode, start_node, end_node, dependencies=dependencies,
    )
    if via_error:
        return via_error, None

    ordered_nodes = [start_node] + [entry["node"] for entry in via_entries] + [end_node]
    for idx, (first, second) in enumerate(zip(ordered_nodes, ordered_nodes[1:]), start=1):
        if first == second:
            return {"error": "duplicate_via_point",
                    "message": f"第 {idx} 段的途经点与相邻地点落在同一路网位置，请调整途经点"}, None

    decision = dependencies._strategy_for_args(args, ctx)
    try:
        route_kwargs = {
            "constraints": args.get("constraints") or {},
            "weights": decision.weights,
            "mode": mode,
            "weather_info": weather_info,
            "road_conditions": context["_route_conditions_snapshot"],
            "strategy_name": decision.name,
            "detour_cap": decision.detour_cap,
        }
        leg_results = [
            dependencies.compute_route(G, ordered_nodes[i], ordered_nodes[i + 1], **route_kwargs)
            for i in range(len(ordered_nodes) - 1)
        ]
        direct = dependencies.compute_route(G, start_node, end_node, **route_kwargs)
        constraints = route_kwargs["constraints"]
        max_distance_m = dependencies.positive_budget(constraints, "max_distance_m")
        max_duration_s = dependencies.positive_budget(constraints, "max_duration_s")
        composite_distance = sum(item["recommended_length_m"] for item in leg_results)
        composite_duration = round(sum(item["duration_min"] for item in leg_results), 1)
        budget_exceeded = (
            (max_distance_m is not None and composite_distance > max_distance_m + 0.15)
            or (max_duration_s is not None and composite_duration * 60 > max_duration_s + 3)
        )
        if budget_exceeded:
            fallback = dependencies.compute_budgeted_ordered_route(
                G, ordered_nodes, constraints=constraints, weights=decision.weights,
                mode=mode, road_conditions=context["_route_conditions_snapshot"],
                weather_info=weather_info, strategy_name=decision.name,
            )
            if fallback is None:
                return {
                    "error": "route_budget_infeasible",
                    "message": "按当前途经顺序，找不到同时满足整程距离或时间上限的路线。请放宽上限或调整途经点。",
                }, None
            dependencies._apply_ordered_budget_fallback(
                leg_results, fallback, detour_cap=decision.detour_cap,
            )
    except dependencies.BudgetSearchIncomplete as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    except ValueError as e:
        return {"error": "route_not_found", "message": str(e)}, None

    point_names = [entry["name"] for entry in via_entries]
    waypoint_names = [start_name] + point_names + [end_name]
    legs = [
        dependencies._route_payload(G, result, waypoint_names[i], waypoint_names[i + 1], mode)
        for i, result in enumerate(leg_results)
    ]
    direct_length = direct["recommended_length_m"] or direct["shortest_length_m"]
    total_length = sum(result["recommended_length_m"] for result in leg_results)
    total_shortest = sum(result["shortest_length_m"] for result in leg_results)
    shortest_duration = round(sum(leg["shortest_duration_min"] for leg in legs), 1)
    constraints = route_kwargs["constraints"]
    max_distance_m = dependencies.positive_budget(constraints, "max_distance_m")
    max_duration_s = dependencies.positive_budget(constraints, "max_duration_s")
    shortest_baseline_feasible = (
        (max_distance_m is None or total_shortest <= max_distance_m + 0.15)
        and (max_duration_s is None or shortest_duration * 60 <= max_duration_s + 3)
    )
    detour_ratio = total_length / direct_length if direct_length > 0 else float("inf")

    def join_path(field):
        merged = []
        for leg in legs:
            part = leg.get(field) or []
            if merged and part and merged[-1] == part[0]:
                part = part[1:]
            merged.extend(part)
        return merged

    points_public = [entry["info"] for entry in via_entries]
    via_public = (points_public[0] if len(points_public) == 1 else {
        "name": "、".join(point_names), "type": "multi", "points": points_public,
    })
    direct_shortest = direct["shortest_length_m"]
    shortest_detour = total_shortest / direct_shortest if direct_shortest > 0 else float("inf")
    payload = {
        "via": via_public,
        "legs": legs,
        "start_name": start_name,
        "end_name": end_name,
        "recommended": join_path("recommended"),
        "shortest": join_path("shortest"),
        "recommended_edge_ids": [edge for leg in legs for edge in leg.get("recommended_edge_ids", [])],
        "shortest_edge_ids": [edge for leg in legs for edge in leg.get("shortest_edge_ids", [])],
        "steps": dependencies._merge_leg_steps(legs),
        "recommended_length_m": round(total_length, 1),
        "shortest_length_m": round(total_shortest, 1),
        "distance_m": round(total_length, 1),
        "detour_ratio": round(detour_ratio, 3),
        "detour_ratio_shortest": round(shortest_detour, 3),
        "duration_min": round(sum(leg["duration_min"] for leg in legs), 1),
        "shortest_duration_min": shortest_duration,
        "shortest_baseline_feasible": shortest_baseline_feasible,
        "mode": mode,
        "strategy": decision.as_dict(),
        "pois": [poi for leg in legs for poi in leg.get("pois", [])],
        "filter_status": ";".join(dict.fromkeys(
            status for leg in legs for status in (leg.get("filter_status") or "").split(";")
            if status
        )),
        "overlap_rate": round(
            sum((leg.get("overlap_rate") or 0) * (leg.get("recommended_length_m") or 0)
                for leg in legs) / total_length, 4
        ) if total_length > 0 else 1.0,
        "applied_weights": decision.weights,
        "degraded": any(bool(leg.get("degraded")) for leg in legs),
        "length_capped": any(bool(leg.get("length_capped")) for leg in legs),
    }
    from agents.result_maintenance import weather_input_fingerprint
    payload["weather_input_sha256"] = weather_input_fingerprint(weather_info)
    for leg in legs:
        leg["weather_input_sha256"] = payload["weather_input_sha256"]
    payload["endpoint_access"] = {
        "start": dependencies._endpoint_access_evidence(args.get("start"), start_node, G_mode, mode),
        "via": [
            entry.get("access") or dependencies._endpoint_access_evidence(entry.get("ref"), entry["node"], G_mode, mode)
            for entry in via_entries
        ],
        "end": dependencies._endpoint_access_evidence(args.get("end"), end_node, G_mode, mode),
        "max_snap_m": dependencies._MAX_ENDPOINT_ACCESS_SNAP_M,
    }
    via_ref = (via_entries[0]["ref"] if len(via_entries) == 1 else {
        "name": "、".join(point_names), "type": "multi",
        "points": [entry["ref"] for entry in via_entries],
    })
    dependencies._attach_route_state(
        payload, "via", args, context, G, decision,
        args["start"], args["end"], via=via_ref, travel_mode=mode,
    )
    verification_error = dependencies._audit_tool_route(
        G, payload, context, ordered_nodes, "via",
    )
    if verification_error:
        return verification_error, None
    # The through-waypoint shortest route is not the direct start/end baseline.
    # Only expose the comparison after independently checking that baseline
    # against the same graph, road conditions, mode and hard constraints.
    if re.search(
        r"(?:绕行|绕路|绕远|多走).{0,8}(?:多少|多远|距离|几米|多长)|(?:多少|多远|几米).{0,6}(?:绕行|绕路|多走)",
        str(context.get("query") or ""),
    ):
        try:
            direct_payload = dependencies._route_payload(G, direct, start_name, end_name, mode)
            dependencies._attach_route_state(direct_payload, "direct", args, context, G, decision,
                                args["start"], args["end"], travel_mode=mode)
            if dependencies._audit_tool_route(G, direct_payload, context, [start_node, end_node], "direct") is None:
                payload["direct_reference_length_m"] = round(direct_length, 1)
                payload["direct_reference_verified"] = True
        except Exception:
            logger.warning("无法核实不经途经点的路线参考", exc_info=True)
    payload["route_events"], payload["road_conditions_applied"], payload["road_condition_overview"] = dependencies.route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    dependencies._annotate_live_traffic_route_effects(payload)
    return payload, {"route": payload, "route_kind": "via"}
