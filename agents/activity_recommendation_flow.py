"""Deterministic activity search and route handoff used by the planner."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class ActivityRecommendationRequest:
    query: str
    original_request: str
    recommendation_query: str
    recommendation_categories: list[str]
    recommendation_activities: list[str]
    recommendation_has_target: bool
    recommendation_is_catalog: bool
    route_to_nearest: bool
    follow_up_requests: list[dict]
    activity_sequence: list[dict]
    named_final: dict | None
    ordered_origin_answer: bool
    activity_revision: Any
    place_request: dict | None
    coord_start: dict | None
    travel_mode: str | None
    uid: str | None


@dataclass(frozen=True)
class ActivityRecommendationHooks:
    tools: Any
    execute_tool: Callable[..., Any]
    explicit_place_start: Callable[..., Any]
    place_request_state: Callable[..., dict]
    candidate_limit: Callable[..., int]
    candidate_radius_m: Callable[..., int]
    candidate_constraints: Callable[..., dict]
    candidate_snapshot_rows: Callable[..., list[dict]]
    build_route_message: Callable[..., str]
    road_condition_feedback: Callable[..., str]
    detect_strategy_hint: Callable[..., str | None]
    normalize_timings: Callable[..., dict]
    route_weather: Callable[..., Any]
    add_route_weather: Callable[..., dict]
    with_next_place_stage: Callable[..., dict]


@dataclass(frozen=True)
class _CandidateSearchSettings:
    start_ref: dict | None
    search_anchor: dict | None
    arguments: dict
    tool_constraints: dict
    request_constraints: dict
    constraint_query: str


def handle(
    request: ActivityRecommendationRequest,
    hooks: ActivityRecommendationHooks,
) -> dict | None:
    """Handle candidate search and optional nearest-route planning.

    Return ``None`` when the request belongs to the model-driven planner path.
    All policy decisions and response text remain the planner's existing rules.
    """
    tools = hooks.tools
    recommendation_query = request.recommendation_query
    recommendation_categories = request.recommendation_categories
    recommendation_activities = request.recommendation_activities
    activity_sequence = request.activity_sequence
    named_final = request.named_final

    should_handle = (
        (recommendation_categories or recommendation_activities)
        and not request.recommendation_has_target
        and (
            not tools.query_requests_route(recommendation_query)
            or request.route_to_nearest
            or bool(activity_sequence and named_final)
            or request.ordered_origin_answer
        )
    )
    if not should_handle:
        return None

    start_ref, search_anchor, clarification = _resolve_search_references(request, hooks)
    if clarification is not None:
        return clarification

    settings, preparation_error = _prepare_candidate_search(
        request, hooks, start_ref=start_ref, search_anchor=search_anchor,
    )
    if preparation_error is not None:
        return preparation_error

    result, artifact = hooks.execute_tool(
        "search_poi_candidates", settings.arguments,
        {"query": recommendation_query, "uid": request.uid},
    )
    candidates = (artifact or {}).get("candidates") if isinstance(artifact, dict) else None
    search_error = _candidate_search_error_response(request, result, candidates)
    if search_error is not None:
        return search_error

    for candidate in candidates:
        candidate["place_id"] = candidate.get("poi_id")

    if request.recommendation_is_catalog:
        return _catalog_response(request, hooks, result, candidates)

    nearest_route = _nearest_route_response(request, hooks, settings, candidates)
    if nearest_route is not None:
        return nearest_route

    return _ranked_candidate_response(request, hooks, settings, result, candidates)


def _resolve_search_references(request, hooks):
    """Resolve a search origin separately from a named nearby search center."""
    tools = hooks.tools
    query = request.query
    original_request = request.original_request
    recommendation_query = request.recommendation_query
    recommendation_categories = request.recommendation_categories
    recommendation_activities = request.recommendation_activities
    follow_up_requests = request.follow_up_requests
    place_request = request.place_request
    travel_mode = request.travel_mode
    activity_revision = request.activity_revision

    start_ref = None
    nearby_reference = tools.recommendation_near_reference_from_text(recommendation_query)
    explicit_origin = (tools.recommendation_explicit_origin_from_text(query)
                       if nearby_reference else tools.recommendation_origin_from_text(query))
    if explicit_origin:
        # 本轮文字明确给出的地点优先于页面附带的 GPS 或地图坐标。
        resolved_origin = hooks.explicit_place_start(query)
        if resolved_origin and not resolved_origin.get("ambiguous_name"):
            start_ref = resolved_origin
        elif resolved_origin and resolved_origin.get("alternatives"):
            choices = [f"{item.get('name')}（{item.get('campus') or '校内'}）"
                       for item in resolved_origin["alternatives"]]
            pending = hooks.place_request_state(
                recommendation_query, activities=recommendation_activities,
                subcategories=recommendation_categories, pending_slot="start",
                follow_up_requests=follow_up_requests, previous=place_request,
                mode=travel_mode if travel_mode in {"walk", "bike", "drive"} else "walk",
            )
            question = "这个起点有多个匹配地点，请选一个。"
            return None, None, {
                "response_kind": "clarify", "message": question, "route": None,
                "route_kind": None, "candidates": None,
                "clarify": {"question": question, "options": choices},
                "place_request": pending, "suggestions": None, "turns": 0,
            }
    elif original_request != query and (
            not place_request or place_request.get("pending_slot") == "start"):
        # 只有当前问题确实在询问起点时，才把简短回答解析为新起点。
        # 例如球类回答“乒乓球”也能命中“乒乓球馆”，不能覆盖已保存起点。
        answered_origin, alternatives = tools.find_poi_ambiguous(query.strip())
        if answered_origin and not alternatives:
            start_ref = {"type": "poi", "name": answered_origin["name"]}
    if start_ref is None and isinstance((place_request or {}).get("start"), dict):
        start_ref = place_request["start"]

    if start_ref is None and isinstance(request.coord_start, dict):
        try:
            lng, lat = float(request.coord_start.get("lng")), float(request.coord_start.get("lat"))
            if -180 <= lng <= 180 and -90 <= lat <= 90:
                start_ref = {"type": "coord", "name": request.coord_start.get("name") or "我的位置",
                             "lng": lng, "lat": lat}
        except (TypeError, ValueError):
            start_ref = None

    search_anchor = None
    if nearby_reference:
        near_poi, alternatives = tools.find_poi_ambiguous(nearby_reference)
        if not near_poi or alternatives:
            question = f"无法确认“{nearby_reference}”是哪个地点，请补充准确名称后再搜索附近餐饮。"
            return None, None, {
                "response_kind": "clarify", "message": question,
                "route": None, "route_kind": None, "candidates": None,
                "clarify": {"question": question, "options": []}, "needs_input": True,
                "place_request": None, "suggestions": None, "turns": 0,
            }
        search_anchor = {"type": "poi", "name": near_poi["name"]}
    elif activity_revision and isinstance((place_request or {}).get("search_anchor"), dict):
        # A change to the food category does not change the named area.
        search_anchor = deepcopy(place_request["search_anchor"])

    if start_ref is None and not search_anchor and not request.recommendation_is_catalog:
        question = "你从哪里出发？可以在地图上点起点，或告诉我所在的地点，我再按路网距离推荐。"
        options = ["地图上选起点", "告诉我所在地点"]
        pending = hooks.place_request_state(
            recommendation_query, activities=recommendation_activities,
            subcategories=recommendation_categories, pending_slot="start",
            follow_up_requests=follow_up_requests, previous=place_request,
            mode=travel_mode if travel_mode in {"walk", "bike", "drive"} else "walk",
        )
        return None, None, {
            "response_kind": "clarify", "message": question,
            "route": None, "route_kind": None, "candidates": None,
            "clarify": {"question": question, "options": options},
            "place_request": pending, "suggestions": None, "turns": 0,
        }

    return start_ref, search_anchor, None


def _prepare_candidate_search(request, hooks, *, start_ref, search_anchor):
    """Build the spatial search arguments from saved and current constraints."""
    recommendation_query = request.recommendation_query
    recommendation_categories = request.recommendation_categories
    recommendation_activities = request.recommendation_activities
    place_request = request.place_request
    travel_mode = request.travel_mode
    recommendation_is_catalog = request.recommendation_is_catalog

    arguments = {
        "subcategories": recommendation_categories,
        "activities": recommendation_activities,
        "mode": (place_request or {}).get("mode") or
                (travel_mode if travel_mode in {"walk", "bike", "drive"} else "walk"),
        "limit": hooks.candidate_limit(
            recommendation_query, recommendation_activities, catalog=recommendation_is_catalog,
        ),
    }
    request_constraints = (place_request or {}).get("constraints") or {}
    constraint_query = str(recommendation_query) + " " + str(request.query)
    try:
        tool_constraints = hooks.candidate_constraints(
            request_constraints, (place_request or {}).get("completed_legs") or [],
            dependencies=(place_request or {}).get("result_dependencies"),
            search_anchor=search_anchor, start=start_ref,
        )
    except (TypeError, ValueError) as exc:
        question = str(exc) or "前序行程的剩余约束暂时无法核验。"
        return None, {
            "response_kind": "clarify", "message": question,
            "route": None, "route_kind": None, "candidates": None, "needs_input": True,
            "clarify": {"question": question, "options": []},
            "place_request": place_request, "suggestions": None, "turns": 0,
        }

    if request_constraints.get("avoid_steps") or re.search(
        r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", constraint_query
    ):
        tool_constraints["avoid_steps"] = True
    if request_constraints.get("avoid_slope") or re.search(
        r"避坡|少爬坡|不想爬坡|避开陡坡", constraint_query
    ):
        tool_constraints["slope"] = "avoid"
    if tool_constraints:
        arguments["constraints"] = tool_constraints
    if search_anchor or (start_ref and not recommendation_is_catalog):
        arguments.update({
            "start": search_anchor or start_ref,
            "max_distance_m": hooks.candidate_radius_m(
                recommendation_query + " " + request.query, recommendation_categories,
            ),
        })

    return _CandidateSearchSettings(
        start_ref=start_ref,
        search_anchor=search_anchor,
        arguments=arguments,
        tool_constraints=tool_constraints,
        request_constraints=request_constraints,
        constraint_query=constraint_query,
    ), None


def _candidate_search_error_response(request, result, candidates):
    """Format failed or empty candidate searches and preserve pending tasks."""
    place_request = request.place_request
    if result.get("error"):
        if isinstance(place_request, dict):
            pending = deepcopy(place_request)
            pending.update({"pending_slot": "follow_up", "candidate_poi_ids": [],
                            "candidate_places": [], "candidate_pool": [], "selected_poi_id": None})
            question = result.get("message") or "附近地点暂时无法核实，请调整条件或稍后重试。"
            return {"response_kind": "clarify", "message": question,
                    "route": None, "route_kind": None, "candidates": None, "needs_input": True,
                    "clarify": {"question": question, "options": []},
                    "place_request": pending, "suggestions": None, "turns": 0}
        return {"response_kind": "chat", "message": result.get("message") or "附近地点暂时无法核实。",
                "route": None, "route_kind": None, "candidates": None,
                "clarify": None, "suggestions": None, "turns": 0}

    if candidates:
        return None

    empty_message = (
        "当前路网和约束下暂未找到候选地点；这不等于现实中不存在，请调整条件后重试。"
        if result.get("route_budget_scope") else
        "校园地点主数据中暂未记录明确支持该用途的场所；这不等于现实中不存在。"
        if request.recommendation_activities else
        result.get("message") or "当前路网范围内没有找到合适的地点。"
    )
    if isinstance(place_request, dict):
        pending = deepcopy(place_request)
        pending.update({"pending_slot": "follow_up", "candidate_poi_ids": [],
                        "candidate_places": [], "candidate_pool": [], "selected_poi_id": None})
        return {"response_kind": "clarify", "message": empty_message,
                "route": None, "route_kind": None, "candidates": None, "needs_input": True,
                "clarify": {"question": empty_message, "options": []},
                "place_request": pending, "suggestions": None, "turns": 0}
    return {"response_kind": "chat", "message": empty_message,
            "route": None, "route_kind": None, "candidates": [],
            "clarify": None, "place_request": None, "suggestions": None, "turns": 0}


def _catalog_response(request, hooks, result, candidates):
    """Return a complete catalog list without requiring an origin."""
    for candidate in candidates:
        candidate["recommendation_start_name"] = ""
    total_count = result.get("total_count")
    if isinstance(total_count, int) and total_count > len(candidates):
        summary = (
            f"校园地点主数据中共有 {total_count} 个匹配地点，当前先列出 {len(candidates)} 个。"
            "可按学部或细分类别缩小范围；开放和使用规则以现场或校方信息为准。"
        )
    else:
        summary = f"校园地点主数据中找到 {len(candidates)} 个匹配地点，已列出候选。开放和使用规则以现场或校方信息为准。"
    pending = hooks.place_request_state(
        request.recommendation_query, activities=request.recommendation_activities,
        subcategories=request.recommendation_categories, pending_slot="selection",
        candidate_poi_ids=[item.get("poi_id") for item in candidates if item.get("poi_id")],
        candidate_places=hooks.candidate_snapshot_rows(candidates),
        follow_up_requests=request.follow_up_requests,
        previous=request.place_request,
        mode=(request.travel_mode if request.travel_mode in {"walk", "bike", "drive"} else "walk"),
    )
    return {"response_kind": "candidates", "message": summary,
            "route": None, "route_kind": None, "candidates": candidates,
            "clarify": None, "place_request": pending,
            "suggestions": None, "turns": 0}


def _nearest_route_response(request, hooks, settings, candidates):
    """Plan to the closest candidate when the user explicitly asks for it."""
    if not request.route_to_nearest:
        return None

    route_request = str(request.recommendation_query) + " " + str(request.query)
    selected_candidate = candidates[0]
    selected_endpoint = {"type": "poi", "name": selected_candidate.get("name", "")}
    if selected_candidate.get("poi_id"):
        selected_endpoint["poi_id"] = selected_candidate["poi_id"]
    route_args = {
        "start": settings.start_ref,
        "end": selected_endpoint,
        "mode": settings.arguments["mode"],
    }
    if settings.tool_constraints:
        route_constraints = dict(settings.tool_constraints)
        for key in ("max_distance_m", "max_duration_s"):
            if settings.request_constraints.get(key) is not None:
                route_constraints[key] = settings.request_constraints[key]
        route_args["constraints"] = route_constraints
    explicit_strategy = hooks.detect_strategy_hint(route_request)
    if explicit_strategy == "greenery":
        route_args["strategy"] = "greenery"
    if re.search(r"平坦优先|少爬坡|少走坡|避坡|不想爬坡", route_request):
        route_args["weights"] = {"distance": 0.2, "slope": 0.6, "scenery": 0.2}
        route_args.setdefault("constraints", {})["slope"] = "avoid"
    elif re.search(r"风景优先|景观优先|赏樱|看风景|风景好", route_request):
        route_args["weights"] = {"distance": 0.15, "slope": 0.15, "scenery": 0.7}
    if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", route_request):
        route_args["constraints"] = {**route_args.get("constraints", {}), "avoid_steps": True}

    weather = hooks.route_weather(route_request)
    route_result, route_artifact = hooks.execute_tool(
        "plan_route", route_args, {"query": route_request, "uid": request.uid},
    )
    route = ((route_artifact or {}).get("route")
             if isinstance(route_artifact, dict) else None)
    if route:
        route["timings_ms"] = hooks.normalize_timings(route.get("timings_ms"), agent=0.0)
        response = {"response_kind": "route",
                    "message": hooks.build_route_message(route)
                    + hooks.road_condition_feedback(route, route_request),
                    "route": route, "route_kind": "direct", "candidates": None,
                    "recommendation_candidates": candidates,
                    "clarify": None, "place_request": None, "suggestions": None, "turns": 0}
        saved_constraints = deepcopy(settings.request_constraints)
        saved_constraints.update({
            "avoid_steps": bool(route_args.get("constraints", {}).get("avoid_steps")),
            "avoid_slope": route_args.get("constraints", {}).get("slope") == "avoid",
        })
        saved_request = {**(request.place_request or {}), "mode": route_args["mode"],
                         "constraints": saved_constraints}
        response = hooks.with_next_place_stage(
            response, selected_candidate, saved_request, request.follow_up_requests,
        )
        return hooks.add_route_weather(response, weather)
    if route_result.get("error"):
        response = {"response_kind": "chat",
                    "message": route_result.get("message") or "找到附近地点，但当前无法生成可靠路线。",
                    "route": None, "route_kind": None, "candidates": None,
                    "clarify": None, "place_request": None, "suggestions": None, "turns": 0}
        return hooks.add_route_weather(response, weather)
    return None


def _ranked_candidate_response(request, hooks, settings, result, candidates):
    """Format distance-ranked candidates and preserve their search snapshot."""
    first = candidates[0]
    start_name = (result.get("start_name")
                  or (settings.search_anchor or settings.start_ref or {}).get("name")
                  or "你选定的起点")
    if isinstance(settings.start_ref, dict) and settings.start_ref.get("type") == "poi":
        for candidate in candidates:
            candidate["recommendation_start_name"] = settings.start_ref.get("name") or ""

    distance = first.get("distance_m")
    if distance is not None:
        center = f"以{start_name}附近为范围" if settings.search_anchor else f"从{start_name}出发"
        summary = f"{center}，我按当前路网估算距离排了 {len(candidates)} 个选项。"
        # Larger lists may open on a later page in the browser. Naming the first item
        # there would refer to a card the user cannot yet see.
        if len(candidates) <= 4:
            raw_category = (first.get("activity_labels") or first.get("subcategory_label")
                            or first.get("subcategory"))
            if isinstance(raw_category, (list, tuple)):
                category = "、".join(
                    str(label).strip() for label in raw_category if str(label).strip()
                )
            else:
                category = str(raw_category or "").strip()
            place_name = str(first.get("name", "候选地点"))
            if category and category in place_name:
                category = ""
            category_suffix = f"（{category}）" if category else ""
            summary += f"最近的是{place_name}{category_suffix}，约 {round(float(distance))} 米。"
    else:
        center = f"{start_name}附近" if settings.search_anchor else f"从{start_name}出发"
        summary = f"我按{center}的路网距离排了 {len(candidates)} 个选项。"
    summary += (
        "参照点和地点到道路的接驳按直线估算，未核实实际通行；点选地点可继续规划路线。"
        if settings.search_anchor else
        "起点和地点到道路的接驳按直线估算，未核实实际通行；点选地点可继续规划路线。"
    )
    if settings.tool_constraints.get("max_duration_s"):
        summary += "候选估时未计入天气，选择后仍需核验整程时间。"

    constraint_query = settings.constraint_query
    pending = hooks.place_request_state(
        request.recommendation_query, activities=request.recommendation_activities,
        subcategories=request.recommendation_categories, pending_slot="selection",
        start=settings.start_ref, search_anchor=settings.search_anchor,
        follow_up_requests=request.follow_up_requests,
        constraints=(request.place_request or {}).get("constraints") or {
            "avoid_steps": bool(re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", constraint_query)),
            "avoid_slope": bool(re.search(r"避坡|少爬坡|不想爬坡|避开陡坡", constraint_query)),
        },
        candidate_poi_ids=[item.get("poi_id") for item in candidates if item.get("poi_id")],
        candidate_places=hooks.candidate_snapshot_rows(candidates),
        previous=request.place_request,
        mode=(request.travel_mode if request.travel_mode in {"walk", "bike", "drive"} else "walk"),
    )
    if isinstance(settings.search_anchor or settings.start_ref, dict) and not request.recommendation_is_catalog:
        from agents.result_maintenance import record_candidate_snapshot

        record_candidate_snapshot(pending, result)
    return {"response_kind": "candidates", "message": summary,
            "route": None, "route_kind": None, "candidates": candidates,
            "clarify": None, "place_request": pending, "suggestions": None, "turns": 0}
