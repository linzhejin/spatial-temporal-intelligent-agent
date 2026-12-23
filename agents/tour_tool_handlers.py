"""Tour route request interpretation and planning handlers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class TourDependencies:
    """Services used to resolve tour stops and build a verified tour route."""

    find_poi_ambiguous: Callable[[str], tuple[Any, list[dict]]]
    prepare_route_context: Callable[..., tuple[dict, Any]]
    plan_common: Callable[[dict, dict], tuple[Any, Any, str, Any]]
    tour_default_max_pois: int
    infer_excluded_tour_poi_names: Callable[[str], set[str]]
    infer_explicit_tour_poi_names: Callable[[str], tuple[list[str], list[str]]]
    search_by_category: Callable[..., list[dict]]
    importance_score: Callable[[dict], float]
    resolve_endpoint: Callable[[dict, Any], tuple[Any, str | None, Any]]
    endpoint_access_evidence: Callable[[dict, Any, Any, str], dict]
    gcj02_to_wgs84: Callable[[float, float], tuple[float, float]]
    snap_wgs_to_network: Callable[..., tuple[Any, Any, Any]]
    strategy_for_args: Callable[[dict, dict], Any]
    compute_tour_route: Callable[..., dict]
    tour_max_total_m: float
    positive_budget: Callable[[dict, str], float | None]
    compute_budgeted_ordered_route: Callable[..., Any]
    budget_search_incomplete_type: type[Exception]
    apply_ordered_budget_fallback: Callable[..., Any]
    route_payload: Callable[..., dict]
    poi_public: Callable[[dict], dict]
    merge_leg_steps: Callable[[list[dict]], list[dict]]
    max_endpoint_access_snap_m: float
    attach_route_state: Callable[..., Any]
    audit_tool_tour: Callable[..., Any]
    route_condition_notices: Callable[..., tuple[Any, Any, Any]]
    annotate_live_traffic_route_effects: Callable[[dict], Any]


def _tour_clause_is_negated(text, position):
    prefix = str(text or "")[:position]
    clause = re.split(r"[，,。；;！？!\n]|但是|不过|然而|但", prefix)[-1]
    return bool(re.search(r"(?:不想|不愿(?:意)?|不希望|不要|不去|(?:先)?别|避免|避开|排除)\s*$", clause))

def _infer_excluded_tour_poi_names(query, *, dependencies: TourDependencies):
    """Resolve places inside explicit negative tour clauses for auto selection."""
    text = str(query or "").strip()
    pattern = (
        r"(?:不想|不愿(?:意)?|不希望|不要|不去|(?:先)?别|避免|避开|排除)\s*"
        r"(?:(?:再)?(?:去|游览|游玩|游逛|逛|经过|途经|途径)\s*)?"
        r"(.*?)(?=(?:但是|不过|然而|但)|[，,。；;！？!\n]|$)"
    )
    excluded = set()
    for match in re.finditer(pattern, text):
        for fragment in re.split(r"(?:以及|和|与|及|、|到|至)", match.group(1)):
            candidate = re.sub(r"^\s*(?:去|到|逛|游览|游玩|经过|途经|途径)+", "", fragment).strip()
            if not candidate:
                continue
            poi, _ = dependencies.find_poi_ambiguous(candidate)
            if poi:
                excluded.add(poi.get("name", candidate))
    return excluded

def _infer_explicit_tour_poi_names(query, *, dependencies: TourDependencies):
    """Recover named tour stops from an explicit multi-place tour request.

    This is a guard against a model call that selects plan_tour but omits the
    poi_names argument. Generic campus-tour requests remain category-driven.
    """
    text = str(query or "").strip()
    excluded = _infer_excluded_tour_poi_names(text, dependencies=dependencies)
    target_patterns = (
        # Destination-first wording: “经过 A 和 B 的游览路线”.
        r"(?:经过|途经|途径)\s*(.+?)(?:的)?(?:游览|游玩|游逛|逛一逛|逛逛|路线|环线)",
        # Place names before a route request: “规划 A 和 B 的游览路线”.
        r"(?:规划|安排|推荐|设计|生成)(?:一条|一段|一圈)?\s*(.+?)(?:的)?(?:游览路线|游玩路线|游逛路线|路线|环线)",
        # Compact title-style request: “A 和 B 游览路线”.
        r"^\s*(?:(?:我想要|我要|我想|帮我|请|带我|给我)\s*)?"
        r"(.+?)(?:的)?(?:游览路线|游玩路线|游逛路线|路线|环线)\s*$",
        # Place names before the tour verb: “去 A 和 B 逛逛”.
        r"(?:去|到)\s*(.+?)(?:游览|游玩|游逛|逛一逛|逛逛|逛遍|转一转|转转|走走)",
        # Tour verb before place names: “游览 A 和 B”.
        r"(?:游览|游玩|游逛|逛一逛|逛逛|逛遍|逛)([^，,。；;！？!\n]*)",
    )
    target_text = None
    for pattern in target_patterns:
        for match in re.finditer(pattern, text):
            if _tour_clause_is_negated(text, match.start()):
                continue
            target_text = match.group(1)
            break
        if target_text is not None:
            break
    if target_text is None:
        return [], []

    target_text = re.split(
        r"[，,。；;！？!\n]|路线|怎么走|多久|大概|预计",
        target_text, maxsplit=1,
    )[0]
    fragments = re.split(r"(?:以及|和|与|及|、)", target_text)
    if len(fragments) < 2:
        return [], []

    names, missing = [], []
    seen = set()
    for fragment in fragments:
        candidate = re.sub(
            r"^\s*(?:(?:一下|一趟|一圈|一条|一段|我要|我想要|我想|帮我|请|带我|给我|"
            r"规划|安排|推荐|设计|生成|经过|途经|途径|去|到)\s*)+",
            "", fragment,
        ).strip()
        candidate = re.sub(r"(?:附近|周边|一带|沿线|景区|景点|看看|游览|游玩|等)+\s*$", "", candidate).strip()
        candidate = re.sub(r"^(?:武汉大学|武大)(?:的)?", "", candidate).strip()
        if not candidate:
            continue
        poi, _ = dependencies.find_poi_ambiguous(candidate)
        if not poi:
            missing.append(candidate)
            continue
        if poi.get("name") in excluded:
            continue
        identity = poi.get("id") or poi.get("name")
        if identity not in seen:
            names.append(poi.get("name", candidate))
            seen.add(identity)
    return names, missing

def _tool_plan_tour(args, ctx, *, dependencies: TourDependencies):
    context, snapshot_error = dependencies.prepare_route_context(
        ctx, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None
    G, G_mode, mode, weather_info = dependencies.plan_common(args, context)

    theme = (args.get("theme") or "scenery").strip()
    theme_map = {
        "sakura": {"subcategory": "sakura"},
        "lake": {"subcategory": "lake"},
        "landmark": {"subcategory": "landmark"},
        "scenery": {"poi_type": "scenery"},
    }
    sel = theme_map.get(theme, {"poi_type": "scenery"})
    max_pois = max(2, min(int(args.get("max_pois", dependencies.tour_default_max_pois) or dependencies.tour_default_max_pois), 8))
    query = context.get("query")
    excluded_names = dependencies.infer_excluded_tour_poi_names(query)
    model_stops = (context.get("_semantic_request") or {}).get("tour_stops") if context.get("_model_dialogue") else None
    requested_names = [str(name).strip() for name in (model_stops or args.get("poi_names") or []) if str(name).strip()]
    if not model_stops:
        inferred_names, inferred_missing = dependencies.infer_explicit_tour_poi_names(query)
        if inferred_names or inferred_missing:
            requested_names = inferred_names
            if inferred_missing:
                return {
                    "error": "tour_poi_not_found",
                    "message": "找不到这些指定游览地点：" + "、".join(inferred_missing)
                               + "。我不会改成普通校园景点环线。",
                    "missing_pois": inferred_missing,
                }, None
    requested_names = [
        name for name in requested_names
        if (dependencies.find_poi_ambiguous(name)[0] or {}).get("name", name) not in excluded_names
    ]
    if len(requested_names) > 8:
        return {
            "error": "too_many_tour_stops",
            "message": "一次游览最多安排 8 个指定地点，请删减后再规划。",
        }, None
    if requested_names:
        pois = []
        missing_names = []
        alternatives = {}
        seen_pois = set()
        for name in requested_names[:8]:
            poi, matches = dependencies.find_poi_ambiguous(name)
            if poi:
                identity = poi.get("id") or poi.get("name")
                if identity not in seen_pois:
                    pois.append(poi)
                    seen_pois.add(identity)
            else:
                missing_names.append(name)
                if matches:
                    alternatives[name] = [match.get("name", "") for match in matches[:5]]
        if missing_names:
            return {
                "error": "tour_poi_not_found",
                "message": "找不到这些指定地点：" + "、".join(missing_names)
                           + "。我不会用其他景点替代，请确认地点名称。",
                "missing_pois": missing_names,
                "alternatives": alternatives,
            }, None
    else:
        pois = dependencies.search_by_category(
            season=args.get("season"), include_minor=False,
            limit=min(max_pois + len(excluded_names), 24), **sel,
        )
        pois = [poi for poi in pois if poi.get("name") not in excluded_names][:max_pois]
    if not requested_names and theme != "scenery" and len(pois) < 2:
        # 主题点太少时并入全校风景点
        additional = dependencies.search_by_category(
            poi_type="scenery", season=args.get("season"), include_minor=False,
            limit=min(max_pois + len(excluded_names), 24),
        )
        pois = [poi for poi in pois + additional if poi.get("name") not in excluded_names][:max_pois]
    if len(pois) < 2:
        if requested_names:
            return {
                "error": "not_enough_tour_stops",
                "message": "指定地点少于两个不同地点，暂时无法生成游览路线。",
                "requested_pois": requested_names,
            }, None
        return {"error": "no_tour_pois", "message": "可游览的校内景点不足，换个主题试试"}, None

    # 起点：可选；默认以重要度最高的点为锚
    start_node, start_name = None, None
    start_access = None
    start_ref = args.get("start")
    if start_ref:
        start_node, start_name, err = dependencies.resolve_endpoint(start_ref, G_mode)
        if err:
            return err, None
        start_access = dependencies.endpoint_access_evidence(start_ref, start_node, G_mode, mode)

    poi_nodes = []
    for p in pois:
        try:
            lng_wgs, lat_wgs = dependencies.gcj02_to_wgs84(p["lon"], p["lat"])
            node, access, snap_error = dependencies.snap_wgs_to_network(
                lng_wgs, lat_wgs, G_mode, p.get("name", "游览地点"),
            )
            if snap_error:
                continue
        except Exception:
            continue
        p2 = dict(p)
        p2["importance"] = dependencies.importance_score(p)
        p2["_endpoint_access"] = access
        poi_nodes.append((p2, node))

    loop = bool(args.get("loop", True)) if start_node is None else bool(args.get("loop", True))
    decision = dependencies.strategy_for_args(args, ctx)
    try:
        result = dependencies.compute_tour_route(
            G, poi_nodes, start_node=start_node, loop=loop,
            constraints=args.get("constraints") or {}, weights=decision.weights,
            mode=mode, max_total_m=dependencies.tour_max_total_m, weather_info=weather_info,
            road_conditions=context["_route_conditions_snapshot"],
            strategy_name=decision.name, detour_cap=decision.detour_cap,
        )
    except dependencies.budget_search_incomplete_type as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    tour_constraints = args.get("constraints") or {}
    try:
        tour_max_distance = dependencies.positive_budget(tour_constraints, "max_distance_m")
        tour_max_duration = dependencies.positive_budget(tour_constraints, "max_duration_s")
    except ValueError:
        return {"error": "invalid_constraints",
                "message": "游览行程的距离或时间上限无效。"}, None
    selected_legs = result.get("legs") or []
    current_tour_distance = sum(leg.get("recommended_length_m", 0) for leg in selected_legs)
    current_tour_duration = round(sum(leg.get("duration_min", 0) for leg in selected_legs), 1)
    tour_budget_exceeded = (
        (tour_max_distance is not None and current_tour_distance > tour_max_distance + 0.15)
        or (tour_max_duration is not None and current_tour_duration * 60 > tour_max_duration + 3)
    )
    if tour_budget_exceeded and selected_legs:
        sequence = list(result.get("ordered_nodes") or [])
        if result.get("loop") and sequence:
            sequence.append(sequence[0])
        try:
            fallback = dependencies.compute_budgeted_ordered_route(
                G, sequence, constraints=tour_constraints, weights=decision.weights,
                mode=mode, road_conditions=context["_route_conditions_snapshot"],
                weather_info=weather_info, strategy_name=decision.name,
            )
        except dependencies.budget_search_incomplete_type as exc:
            return {"error": "route_search_incomplete", "message": str(exc)}, None
        if fallback is None:
            return {
                "error": "tour_budget_infeasible",
                "message": "按当前景点顺序，找不到同时满足整程距离或时间上限的游览路线。请放宽上限或减少景点。",
            }, None
        try:
            dependencies.apply_ordered_budget_fallback(
                selected_legs, fallback, detour_cap=decision.detour_cap,
            )
        except ValueError as exc:
            return {"error": "route_search_incomplete", "message": str(exc)}, None
        result["total_length_m"] = round(sum(
            leg["recommended_length_m"] for leg in selected_legs
        ), 1)
        result["budget_fallback"] = True
        result["budget_search_ms"] = fallback.get("search_ms")
    if requested_names:
        required_names = {poi.get("name") for poi in pois}
        routed_names = {poi.get("name") for poi in result.get("ordered_pois", [])}
        omitted_names = sorted(name for name in required_names if name not in routed_names)
        if omitted_names:
            return {
                "error": "tour_stops_unroutable",
                "message": "指定地点无法全部纳入同一条可行路线：" + "、".join(omitted_names)
                           + "。我不会静默删掉这些地点。",
                "missing_pois": omitted_names,
            }, None
    if not result["legs"]:
        return {"error": "tour_failed", "message": "这些景点之间暂时无法连通，换一批试试"}, None

    legs_payload = []
    seq_names = [start_name] if start_name else []
    seq_names += [p["name"] for p in result["ordered_pois"]]
    for i, leg in enumerate(result["legs"]):
        a = seq_names[i] if i < len(seq_names) else f"第{i + 1}站"
        b = seq_names[i + 1] if i + 1 < len(seq_names) else seq_names[0]
        legs_payload.append(dependencies.route_payload(G, leg, a, b, mode))

    ordered_public = [dependencies.poi_public(p) for p in result["ordered_pois"]]
    for public_poi, source_poi in zip(ordered_public, result["ordered_pois"]):
        public_poi["endpoint_access"] = source_poi.get("_endpoint_access")
    payload = {
        "tour": {
            "theme": theme,
            "ordered_pois": ordered_public,
            "loop": result["loop"],
            "legs": legs_payload,
            "total_length_m": result["total_length_m"],
            "duration_min": round(sum(leg["duration_min"] for leg in legs_payload), 1),
            "dropped": [p.get("name", "") for p in result["dropped"]],
            "mode": mode,
        },
        # 前端兼容：整条环线作为 recommended 返回
        "start_name": seq_names[0] if seq_names else "",
        "recommended": [c for leg in legs_payload for c in leg["recommended"]],
        "recommended_edge_ids": [
            edge for leg in legs_payload for edge in leg["recommended_edge_ids"]
        ],
        "steps": dependencies.merge_leg_steps(legs_payload),
        "recommended_length_m": result["total_length_m"],
        "distance_m": result["total_length_m"],
        "budget_fallback": bool(result.get("budget_fallback")),
        "budget_search_ms": result.get("budget_search_ms"),
        "mode": mode,
        "strategy": decision.as_dict(),
        "endpoint_access": {
            "start": start_access,
            "places": [p.get("_endpoint_access") for p in result["ordered_pois"]],
            "max_snap_m": dependencies.max_endpoint_access_snap_m,
        },
    }
    state_pois = [{"name": p["name"], "type": "poi"} for p in ordered_public]
    state_start = args.get("start") or state_pois[0]
    state_end = state_start if result["loop"] else state_pois[-1]
    dependencies.attach_route_state(
        payload, "tour", args, context, G, decision,
        state_start, state_end,
        tour={"theme": theme, "pois": state_pois, "loop": result["loop"]},
        travel_mode=mode,
    )
    verification_error = dependencies.audit_tool_tour(
        G, payload, context, result, poi_nodes, start_node, mode,
    )
    if verification_error:
        return verification_error, None
    payload["route_events"], payload["road_conditions_applied"], payload["road_condition_overview"] = dependencies.route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    dependencies.annotate_live_traffic_route_effects(payload)
    return payload, {"route": payload, "route_kind": "tour"}
