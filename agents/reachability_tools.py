"""Reachability candidate preparation and search tool handlers."""

from __future__ import annotations

import logging
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Collection, Mapping

import networkx as nx

from agents.reachability_components import (
    _ReachabilityCandidatePool, _ReachabilityPathPolicy, _ReachabilitySearchState,
)
from spatial.road_conditions import RoadConditionsUnavailableError
from spatial.routing import BudgetSearchIncomplete

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReachabilityDependencies:
    """Compatibility-facing services needed by the reachability workflow."""

    mode_speeds_kmh: Mapping[str, float]
    infer_recommendation_subcategories: Callable[[str], list[str] | None]
    resolve_activity_query: Callable[[str], dict | None]
    activity_subcategories: Mapping[str, Collection[str]]
    search_poi_categories: Callable[..., list[dict]]
    has_source_backed_record: Callable[[dict], bool]
    online_dining_subcategories: Collection[str]
    search_amap_dining_for_start: Callable[..., dict]
    ensure_graph: Callable[[], Any]
    get_routing_index: Callable[[Any], Any]
    resolve_endpoint: Callable[[dict, Any], tuple[Any, str, Any]]
    list_conditions: Callable[..., list[dict]]
    apply_conditions_to_graph: Callable[..., tuple[Any, dict, Any, Any]]
    positive_budget: Callable[[dict, str], float | None]
    endpoint_access_evidence: Callable[[dict, Any, Any, str], dict]
    gcj02_to_wgs84: Callable[[float, float], tuple[float, float]]
    get_nearest_node: Callable[..., Any]
    get_node_coords: Callable[[Any, Any], tuple[float, float]]
    haversine: Callable[[float, float, float, float], float]
    poi_public: Callable[..., dict]
    diversify_candidate_categories: Callable[..., list[dict]]
    reachability_max_access_snap_m: float
    data_version_for_graph: Callable[[Any], str]
    current_road_condition_version: Callable[[Any], str]

def _validate_reachability_budget(args, mode, *, dependencies: ReachabilityDependencies):
    """Normalize one distance or time budget into the route-search limits."""
    has_distance = args.get("max_distance_m") is not None
    has_time = args.get("max_time_min") is not None
    if has_distance and has_time:
        return None, {
            "error": "invalid_reachability_budget",
            "message": "最大距离和最大时间只能选一个",
        }
    max_time = 10.0 if not has_distance and not has_time else None
    try:
        if has_distance:
            max_distance = float(args["max_distance_m"])
            if not math.isfinite(max_distance) or not 1 <= max_distance <= 10000:
                raise ValueError
        else:
            max_time = float(args["max_time_min"] if has_time else max_time)
            if not math.isfinite(max_time) or not 1 <= max_time <= 180:
                raise ValueError
            max_distance = max_time * dependencies.mode_speeds_kmh[mode] * 1000.0 / 60.0
    except (TypeError, ValueError):
        return None, {
            "error": "invalid_reachability_budget",
            "message": "距离需为 1–10000 米，时间需为 1–180 分钟",
        }
    return (max_distance, max_time, has_distance, has_time), None

def _prepare_reachability_candidates(
    args, context, start_ref, mode, max_distance, *, dependencies: ReachabilityDependencies,
):
    subcategory = args.get("subcategory")
    raw_subcategories = args.get("subcategories")
    subcategories = (
        [str(item) for item in raw_subcategories if item]
        if isinstance(raw_subcategories, list) else []
    )
    if not subcategories and subcategory:
        subcategories = [subcategory]
    query = context.get("query", "") if isinstance(context, dict) else ""
    if not subcategories and not args.get("activities"):
        subcategories = dependencies.infer_recommendation_subcategories(query) or []

    activity_request = dependencies.resolve_activity_query(query)
    activities = (
        [str(value) for value in args.get("activities", []) if value]
        if isinstance(args.get("activities"), list) else []
    )
    if (activity_request and activity_request.get("status") == "needs_clarification"
            and not activities):
        question = activity_request["question"]
        return None, ({"question": question, "options": activity_request["options"]}, {
            "clarify": {"question": question, "options": activity_request["options"]},
        })
    if activity_request and activity_request.get("status") == "resolved" and not activities:
        activities = list(activity_request.get("activities") or activities)
        subcategories = list(activity_request.get("subcategories") or subcategories)
    elif activities and not subcategories:
        subcategories = list(dict.fromkeys(
            category for activity in activities
            for category in dependencies.activity_subcategories.get(activity, ())
        ))

    poi_type = args.get("poi_type")
    keyword = (args.get("keyword") or "").strip()
    include_minor = bool(args.get("include_minor", True))
    season = args.get("season")
    supplied_pool = context.get("_candidate_pool") if isinstance(context, dict) else None
    places = (
        deepcopy(supplied_pool) if isinstance(supplied_pool, list)
        else dependencies.search_poi_categories(
            subcategories or None, poi_type, keyword, season,
            include_minor, activities=activities,
        )
    )
    model_pool = (
        isinstance(supplied_pool, list)
        and isinstance(context, dict)
        and context.get("_model_dialogue") is True
    )
    excluded_candidate_ids = (
        set(context.get("_excluded_candidate_ids") or []) if model_pool else set()
    )
    places = [poi for poi in places if (
        dependencies.has_source_backed_record(poi) or (
            model_pool and poi.get("source") == "amap_online"
            and str(poi.get("id") or poi.get("poi_id") or "").startswith("amap:")
            and poi.get("coordinate_system") == "GCJ-02"
            and bool(str(poi.get("name") or "").strip())
            and isinstance(poi.get("coordinates"), dict)
            and all(isinstance(poi["coordinates"].get(axis), (int, float))
                    and math.isfinite(poi["coordinates"][axis]) for axis in ("lng", "lat"))
        )
    ) and (not model_pool or (poi.get("poi_id") or poi.get("id")) not in excluded_candidate_ids)]

    online_dining = {"status": "not_requested", "candidates": []}
    if set(subcategories) & dependencies.online_dining_subcategories and not isinstance(supplied_pool, list):
        local_canteens = [poi for poi in places if poi.get("subcategory") == "canteen"
                          and dependencies.has_source_backed_record(poi)]
        online_dining = dependencies.search_amap_dining_for_start(
            start_ref, mode, subcategories, radius_m=min(int(max_distance), 5000),
        )
        places = local_canteens + list(online_dining.get("candidates") or [])
    return _ReachabilityCandidatePool(
        query=query,
        subcategories=subcategories,
        activities=activities,
        places=places,
        online_dining=online_dining,
    ), None

def _prepare_reachability_search(
    args, context, mode, start_ref, *, dependencies: ReachabilityDependencies,
):
    """Load and validate the frozen graph/condition context for a search."""
    scope_distance = context.get("_search_scope_distance_m") if context.get("_model_dialogue") is True else None
    scope_duration = context.get("_search_scope_duration_s") if context.get("_model_dialogue") is True else None
    if scope_distance is not None:
        try:
            scope_distance = float(scope_distance)
            if not math.isfinite(scope_distance) or not 1 <= scope_distance <= 10000:
                raise ValueError
        except (TypeError, ValueError):
            return None, {"error": "invalid_reachability_budget", "message": "搜索半径无效。"}
    if scope_duration is not None:
        try:
            scope_duration = float(scope_duration)
            if not math.isfinite(scope_duration) or scope_duration <= 0:
                raise ValueError
        except (TypeError, ValueError):
            return None, {"error": "invalid_reachability_budget", "message": "搜索时间上限无效。"}
    graph = context.get("_route_graph_snapshot")
    if graph is None:
        graph = dependencies.ensure_graph()
    if graph is None:
        return None, {"error": "network_unavailable", "message": "校园路网暂时不可用"}
    mode_graph = dependencies.get_routing_index(graph).for_mode(mode).graph
    start_node, start_name, error = dependencies.resolve_endpoint(start_ref, mode_graph)
    if error:
        return None, error

    try:
        active_conditions = (context["_route_conditions_snapshot"]
                             if "_route_conditions_snapshot" in context
                             else dependencies.list_conditions(strict=True))
    except Exception:
        logger.exception("读取路况失败，拒绝按错误的可达范围推荐地点")
        return None, {
            "error": "road_conditions_unavailable",
            "message": "当前路况暂时无法确认，附近地点候选暂不可核实。",
        }
    try:
        mode_graph, road_penalties, _, conditions_applied = dependencies.apply_conditions_to_graph(
            mode_graph, active_conditions, mode, strict=True,
        )
    except RoadConditionsUnavailableError:
        logger.exception("路况事件无法匹配当前路网，拒绝生成可达地点结果")
        return None, {
            "error": "road_conditions_unavailable",
            "message": "当前管制信息无法与路网对应，附近地点暂不可核实。",
        }
    from spatial.routing import _filter_by_constraints
    constraints = args.get("constraints") or {}
    if not isinstance(constraints, dict):
        return None, {"error": "invalid_constraints", "message": "通行约束格式不正确"}
    if "avoid_steps" in constraints and not isinstance(constraints["avoid_steps"], bool):
        return None, {"error": "invalid_constraints", "message": "avoid_steps 必须是布尔值"}
    if ("require_verified_accessibility" in constraints
            and not isinstance(constraints["require_verified_accessibility"], bool)):
        return None, {"error": "invalid_constraints", "message": "无障碍核验要求必须是布尔值。"}
    if constraints.get("require_verified_accessibility"):
        return None, {
            "error": "accessibility_unverified",
            "message": "地点与道路的接驳及全程无障碍信息尚未核实，暂不能确认满足该要求。",
        }
    try:
        route_distance_limit = dependencies.positive_budget(constraints, "max_distance_m")
        route_duration_limit = dependencies.positive_budget(constraints, "max_duration_s")
    except ValueError:
        return None, {"error": "invalid_constraints", "message": "路线距离或时间上限无效。"}
    filtered_graph, _filter_status, _ = _filter_by_constraints(mode_graph, constraints)
    tagged_steps_before = {
        (u, v, k) for u, v, k, data in mode_graph.edges(keys=True, data=True)
        if "steps" in str(data.get("highway", "")).lower().split(";")
        or (isinstance(data.get("highway"), (list, tuple)) and "steps" in data.get("highway"))
    }
    tagged_steps_after = {(u, v, k) for u, v, k in filtered_graph.edges(keys=True)}
    known_tagged_steps_filtered = len(tagged_steps_before - tagged_steps_after)
    avoid_steps_requested = bool(constraints.get("avoid_steps", False))
    if start_node not in filtered_graph:
        return None, {
            "error": "start_unreachable",
            "message": f"起点「{start_name}」在当前出行方式或管制条件下无法接入路网",
        }

    start_access = dependencies.endpoint_access_evidence(start_ref, start_node, filtered_graph, mode)
    try:
        start_access_distance = float(start_access["snap_distance_m"])
    except (KeyError, TypeError, ValueError):
        return None, {
            "error": "start_access_unavailable",
            "message": "起点到可规划道路的接驳距离暂时无法核实，附近地点候选暂不可用。",
        }
    if not math.isfinite(start_access_distance):
        return None, {
            "error": "start_access_unavailable",
            "message": "起点到可规划道路的接驳距离暂时无法核实，附近地点候选暂不可用。",
        }
    return _ReachabilitySearchState(
        graph=graph,
        filtered_graph=filtered_graph,
        start_node=start_node,
        start_name=start_name,
        start_access=start_access,
        start_access_distance=start_access_distance,
        route_distance_limit=route_distance_limit,
        route_duration_limit=route_duration_limit,
        known_tagged_steps_filtered=known_tagged_steps_filtered,
        avoid_steps_requested=avoid_steps_requested,
        scope_distance=scope_distance,
        scope_duration=scope_duration,
        road_penalties=road_penalties,
        conditions_applied=conditions_applied,
        active_conditions=active_conditions,
    ), None

def _tool_find_reachable_places(args, ctx, *, dependencies: ReachabilityDependencies):
    """按已标注路网搜索候选地点，将起点与地点的接驳估算计入距离。"""
    mode = args.get("mode") or "walk"
    if mode not in ("walk", "bike", "drive"):
        mode = "walk"
    budget, budget_error = _validate_reachability_budget(args, mode, dependencies=dependencies)
    if budget_error is not None:
        return budget_error, None
    max_distance, max_time, has_distance, has_time = budget

    start_ref = args.get("start")
    if not isinstance(start_ref, dict):
        return {"error": "invalid_endpoint", "message": "起点格式不正确"}, None
    context = dict(ctx) if isinstance(ctx, dict) else {}
    activities = args.get("activities")
    constraints = args.get("constraints") or {}
    intent = context.get("_semantic_request")
    sports = {"basketball", "badminton", "table_tennis", "football", "volleyball", "tennis",
              "running", "fitness", "swimming"}
    if (context.get("_model_dialogue") is True and
            isinstance(intent, dict) and intent.get("operation") == "place_search" and
            not isinstance(context.get("_candidate_pool"), list) and
            isinstance(activities, list) and len(activities) == 1 and
            isinstance(activities[0], str) and activities[0] in sports and
            has_distance and 100 <= max_distance <= 5000 and isinstance(constraints, dict) and
            constraints.get("max_duration_s") is None and context.get("_search_scope_duration_s") is None):
        # The local catalogue alone is not a complete sport search. Reuse the
        # normal provider discovery, which calls this function with a bounded
        # candidate pool and the same frozen route/condition snapshots.
        from agents.discovery import search_places_for_dialogue
        return search_places_for_dialogue(args, context)
    search, search_error = _prepare_reachability_search(
        args, context, mode, start_ref, dependencies=dependencies,
    )
    if search_error is not None:
        return search_error, None
    graph = search.graph
    filtered_graph = search.filtered_graph
    start_node = search.start_node
    start_name = search.start_name
    start_access = search.start_access
    start_access_distance = search.start_access_distance
    route_distance_limit = search.route_distance_limit
    route_duration_limit = search.route_duration_limit
    known_tagged_steps_filtered = search.known_tagged_steps_filtered
    avoid_steps_requested = search.avoid_steps_requested
    scope_distance = search.scope_distance
    scope_duration = search.scope_duration
    road_penalties = search.road_penalties
    conditions_applied = search.conditions_applied
    active_conditions = search.active_conditions

    # A time-limited request needs a fastest path, not a distance cutoff at the
    # nominal speed. For distance-limited requests preserve shortest-distance ranking.
    by_time = max_time is not None
    meters_per_minute = dependencies.mode_speeds_kmh[mode] * 1000.0 / 60.0
    path_policy = _ReachabilityPathPolicy(
        graph=filtered_graph, start_node=start_node, mode=mode, by_time=by_time,
        max_distance=max_distance, max_time=max_time,
        start_access_distance=start_access_distance,
        route_distance_limit=route_distance_limit,
        route_duration_limit=route_duration_limit,
        scope_distance=scope_distance, scope_duration=scope_duration,
        road_penalties=road_penalties,
    )
    try:
        paths, fastest_bounds, shortest_bounds = path_policy.search_paths()
    except (nx.NodeNotFound, nx.NetworkXError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("可达地点搜索失败: %s", exc, exc_info=True)
        return {"error": "reachability_failed", "message": "附近地点暂时查不到，请稍后重试"}, None

    candidate_pool, clarification = _prepare_reachability_candidates(
        args, context, start_ref, mode, max_distance, dependencies=dependencies,
    )
    if clarification is not None:
        return clarification
    query = candidate_pool.query
    subcategories = candidate_pool.subcategories
    places = candidate_pool.places
    online_dining = candidate_pool.online_dining

    reachable = []
    excluded_long_access = 0
    for poi in places:
        coords = poi.get("coordinates") or {}
        try:
            poi_lng_gcj = float(coords.get("lng", poi.get("lon", poi.get("lng"))))
            poi_lat_gcj = float(coords.get("lat", poi.get("lat")))
            poi_lng_wgs, poi_lat_wgs = dependencies.gcj02_to_wgs84(poi_lng_gcj, poi_lat_gcj)
            node = dependencies.get_nearest_node(filtered_graph, poi_lng_wgs, poi_lat_wgs)
            if node not in paths:
                continue
            if ((fastest_bounds is not None and node not in fastest_bounds)
                    or (shortest_bounds is not None and node not in shortest_bounds)):
                continue
            node_lng, node_lat = dependencies.get_node_coords(filtered_graph, node)
            access_distance = dependencies.haversine(poi_lat_wgs, poi_lng_wgs, node_lat, node_lng)
            if access_distance > dependencies.reachability_max_access_snap_m:
                excluded_long_access += 1
                continue
        except (TypeError, ValueError, KeyError, RuntimeError):
            continue
        try:
            if (scope_distance is not None
                    and start_access_distance + access_distance > scope_distance):
                continue
            access_duration_s = (start_access_distance + access_distance) / meters_per_minute * 60.0
            if scope_duration is not None and access_duration_s > scope_duration:
                continue
            metrics = path_policy.candidate_metrics(paths[node], node, access_distance)
            if metrics is None:
                continue
            network_path_distance, network_path_time = metrics
            network_distance = start_access_distance + network_path_distance + access_distance
            estimated_time = network_path_time + (start_access_distance + access_distance) / meters_per_minute
        except BudgetSearchIncomplete:
            return {"error": "reachability_incomplete", "message": "路线约束下的地点尚无法完整核验，请缩小范围后重试。"}, None
        except (AttributeError, TypeError, ValueError, KeyError, RuntimeError):
            logger.warning("可达地点路径信息发生变化，拒绝返回部分候选", exc_info=True)
            return {"error": "reachability_failed", "message": "附近地点暂时查不到，请稍后重试"}, None
        if ((by_time and estimated_time > max_time + 1e-9)
                or (not by_time and network_distance > max_distance + 1e-9)
                or (scope_distance is not None and network_distance > scope_distance + 1e-9)
                or (scope_duration is not None and estimated_time * 60.0 > scope_duration + 1e-9)):
            continue
        public = dependencies.poi_public(poi, with_provenance=True)
        public["network_path_distance_m"] = round(network_path_distance)
        public["network_distance_m"] = round(network_distance)
        public["distance_m"] = round(network_distance)
        public["distance_basis"] = "network_path_plus_unverified_straight_line_access_estimate"
        public["start_access_m"] = round(start_access_distance, 1)
        public["access_snap_m"] = round(access_distance, 1)
        public["access_link_verified"] = False
        public["access_link_basis"] = "straight_line_to_nearest_network_node"
        public["start_access_link_verified"] = False
        if avoid_steps_requested:
            public["step_access_status"] = "known_tagged_steps_filtered_unknown_edges_unverified"
        public["estimated_duration_min"] = round(estimated_time, 1)
        reachable.append(public)

    distance_first = (context.get("_distance_first") is True
                      or bool(re.search(r"最近|距离优先|离.{0,12}最近|最短距离", query)))
    reachable = dependencies.diversify_candidate_categories(
        reachable, subcategories, distance_first=distance_first,
    )
    total_count = len(reachable)
    limit = max(1, min(int(args.get("limit", 8) or 8), 20))
    reachable = reachable[:limit]
    result = {
        "start_name": start_name,
        "mode": mode,
        "count": len(reachable),
        "total_count": total_count,
        "has_more": total_count > len(reachable),
        "candidates": reachable,
        "reachability_basis": "network_path_plus_unverified_straight_line_access_estimate",
        "path_selection_basis": "minimum_estimated_duration" if by_time else "minimum_network_distance",
        "route_budget_scope": "current_leg_only" if (route_distance_limit is not None or route_duration_limit is not None) else None,
        "start_access": start_access,
        "max_distance_m": round(max_distance),
        "max_time_min": round(max_time, 1) if max_time is not None else None,
        "max_access_snap_m": dependencies.reachability_max_access_snap_m,
        "excluded_long_access_count": excluded_long_access,
        "avoid_steps_requested": avoid_steps_requested,
        "known_tagged_steps_filtered": known_tagged_steps_filtered if avoid_steps_requested else 0,
        "step_access_status": (
            "known_tagged_steps_filtered_unknown_edges_unverified"
            if avoid_steps_requested else "not_requested"
        ),
        "remaining_step_access_verified": False if avoid_steps_requested else None,
        "road_conditions_applied": conditions_applied,
        "data_version": dependencies.data_version_for_graph(graph),
        "road_condition_version": dependencies.current_road_condition_version(active_conditions),
        "data_source": "校园 POI 主数据与当前交通方式可用的已标记路网",
        "recommendation_order": "distance_first" if distance_first else "category_balanced",
        "geometry_crs": "GCJ-02",
        "access_link_note": "起点和地点到最近路网节点的末端接驳只按直线距离估算，未核实是否存在实际步行通道；地点接驳距离超过 80 米的不列为候选。候选地点应再用路线工具核查。",
        "estimate_note": ("距离由起点接驳、路网路径和地点接驳组成；两端接驳均为未核实的直线估算。"
                          "时间按该路径的出行方式、已标注坡度、台阶和有效缓行估算，未计入天气，不等同导航实时 ETA。"
                          + ("时间范围使用估算时间最短的路网路径，显示距离对应此路径，不一定是最短距离。"
                             if by_time else "距离范围使用符合当前路段约束的最短距离路径，显示时间对应此路径。")
                          + ("路线距离和时间上限只核对当前路段；多段行程还需核验整程。"
                             if route_distance_limit is not None or route_duration_limit is not None else "")),
    }
    if online_dining.get("status") != "not_requested":
        result["online_dining_status"] = online_dining.get("status")
        result["online_dining_observed_at"] = online_dining.get("observed_at")
        result["online_dining_has_more"] = bool(online_dining.get("has_more"))
    if not reachable:
        if online_dining.get("status") in {"missing_key", "provider_error", "network_error"}:
            result["message"] = "在线餐饮查询暂时不可用，请稍后重试；此次没有用旧商户记录补位。"
        elif online_dining.get("status") == "ok":
            result["message"] = "本次在线查询没有返回当前范围内可核对的餐饮结果；这不代表附近没有店。"
        else:
            result["message"] = "当前路网估算范围内没有找到候选地点；地点入口与末端通道尚未逐一核实，可扩大范围或换个类别。"
    return result, {"candidates": reachable}
