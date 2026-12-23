"""Ordered itinerary budget handling with explicit routing dependencies."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from agents.parser import detect_travel_mode


@dataclass(frozen=True)
class ItineraryDependencies:
    """Services required to plan and verify an itinerary."""

    ordered_via_request: Callable[[str], dict | None]
    max_via_points: int
    plan_via_route: Callable[[dict, Any], tuple[Any, Any]]
    estimate_duration_min: Callable[[float, str], float]
    positive_budget: Callable[[dict, str], float | None]


def _tool_plan_itinerary(args, ctx, *, dependencies: ItineraryDependencies):
    """Plan an ordered stop list and enforce the stated total-time budget."""
    ordered = dependencies.ordered_via_request((ctx or {}).get("query", ""))
    if ordered:
        # Tool choice and itinerary arguments are model output. Reconstruct a
        # bare ordered trip from the actual request before any default loop,
        # dwell or invented budget can constrain it.
        query = ctx["query"]
        mode, _explicit_mode = detect_travel_mode(query)
        constraints = {}
        if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", query):
            constraints["avoid_steps"] = True
        if re.search(r"避坡|避开陡坡|少爬坡", query):
            constraints["slope"] = "avoid"
        return dependencies.plan_via_route({
            "start": {"name": ordered["start"], "type": "poi"},
            "end": {"name": ordered["end"], "type": "poi"},
            "via_points": [{"name": name, "type": "poi"} for name in ordered["via"]],
            "mode": mode, "constraints": constraints,
        }, ctx)
    stops = args.get("stops")
    if not isinstance(stops, list) or not 1 <= len(stops) <= dependencies.max_via_points:
        return {"error": "invalid_itinerary", "message": "行程至少需要 1 个、最多 10 个途经地点。"}, None
    raw_budget = args.get("time_budget_min")
    raw_dwell = args.get("stop_duration_min", 15)
    if isinstance(raw_budget, bool) or isinstance(raw_dwell, bool):
        return {"error": "invalid_itinerary", "message": "请提供有效的总时间和每站停留时间。"}, None
    try:
        budget = float(raw_budget)
        dwell = float(raw_dwell)
    except (TypeError, ValueError):
        return {"error": "invalid_itinerary", "message": "请提供有效的总时间和每站停留时间。"}, None
    if (not math.isfinite(budget) or budget <= 0 or budget > 1440
            or not math.isfinite(dwell) or dwell < 0 or dwell > 240):
        return {"error": "invalid_itinerary", "message": "总时间需在 1 到 1440 分钟内，每站停留时间需在 0 到 240 分钟内。"}, None
    requested_budget = budget
    planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                    if isinstance(ctx, dict) else None) or time.time()
    if isinstance(ctx, dict):
        ctx.setdefault("_route_plan_now_epoch", planning_now)
    raw_deadline = args.get("_execution_deadline_epoch")
    execution_deadline = None
    if raw_deadline is not None:
        if isinstance(raw_deadline, bool):
            return {"error": "invalid_itinerary", "message": "行程截止时间无效。"}, None
        try:
            execution_deadline = float(raw_deadline)
        except (TypeError, ValueError):
            return {"error": "invalid_itinerary", "message": "行程截止时间无效。"}, None
        if not math.isfinite(execution_deadline) or execution_deadline <= 0:
            return {"error": "invalid_itinerary", "message": "行程截止时间无效。"}, None
        remaining_min = (execution_deadline - planning_now) / 60.0
        if remaining_min <= 0:
            return {
                "status": "over_budget",
                "deadline_expired": True,
                "time_budget_min": 0.0,
                "total_duration_min": 0.0,
                "over_by_min": round(-remaining_min, 1),
                "next_step": "原行程截止时间已过；不要重置原预算，请询问用户是否确认新的出发时间或截止时间。",
            }, None
        budget = min(budget, remaining_min)
    start = args.get("start")
    if not isinstance(start, dict) or not start.get("name"):
        return {"error": "invalid_itinerary", "message": "行程起点无效。"}, None

    end = args.get("end") or start
    route_args = {
        "start": start,
        "end": end,
        "via_points": stops,
        "mode": args.get("mode", "walk"),
        "constraints": args.get("constraints") or {},
        "weights": args.get("weights"),
        "strategy": args.get("strategy"),
        "strategy_source": args.get("strategy_source", "explicit_nl"),
    }
    route, artifact = dependencies.plan_via_route(route_args, ctx)
    if not isinstance(route, dict) or route.get("error"):
        return route if isinstance(route, dict) else {
            "error": "itinerary_route_invalid", "message": "路线计算未返回可用结果。"
        }, None
    verification = route.get("route_verification")
    verified_path = (verification.get("paths") or {}).get("recommended") if isinstance(verification, dict) else None
    measured = (verified_path or verification or {}).get("measured_length_m") if isinstance(verification, dict) else None
    if (not isinstance(verification, dict) or verification.get("status") != "pass"
            or not isinstance(route.get("route_state"), dict)
            or route["route_state"].get("route_kind") != "via"):
        return {"error": "itinerary_verification_failed",
                "message": "行程所用路线尚未通过道路与途经点核验，不能据此判断时间预算。"}, None
    try:
        travel = float(route.get("duration_min"))
        distance = float(route.get("recommended_length_m", route.get("distance_m")))
        measured = float(measured)
        if (not math.isfinite(travel) or travel < 0
                or not math.isfinite(distance) or distance < 0
                or not math.isfinite(measured) or measured < 0):
            raise ValueError
    except (TypeError, ValueError):
        return {"error": "itinerary_estimate_missing", "message": "路线缺少有效的路网距离或时间估算，暂时不能判断是否满足预算。"}, None
    route_legs = route.get("legs")
    if not isinstance(route_legs, list) or not route_legs:
        return {"error": "itinerary_verification_failed",
                "message": "行程缺少逐段时间，无法核对总时间预算。"}, None
    try:
        leg_times = [float(leg["duration_min"]) for leg in route_legs]
        if any(not math.isfinite(value) or value < 0 for value in leg_times):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return {"error": "itinerary_verification_failed",
                "message": "行程逐段时间无效，无法核对总时间预算。"}, None
    leg_count = len(route_legs)
    mode = route_args["mode"]
    minimum_travel = dependencies.estimate_duration_min(measured, mode)
    duration_tolerance = 0.1 * leg_count + 0.05
    if (not math.isclose(distance, measured, abs_tol=max(0.15, 0.15 * leg_count))
            or not math.isclose(travel, sum(leg_times), abs_tol=duration_tolerance)
            or travel + duration_tolerance < minimum_travel):
        return {"error": "itinerary_verification_failed",
                "message": "行程的路网距离或通行时间与已核验路线不一致，不能据此判断时间预算。"}, None

    dwell_total = dwell * len(stops)
    total = travel + dwell_total
    try:
        hard_max_duration_s = dependencies.positive_budget(
            route_args["constraints"], "max_duration_s",
        )
    except ValueError:
        return {"error": "invalid_constraints",
                "message": "最大行程时间须为有效的正数秒数。"}, None
    effective_budget = min(
        budget, hard_max_duration_s / 60 if hard_max_duration_s is not None else budget,
    )
    over_by = max(0.0, total - effective_budget)
    summary = {
        "status": "feasible" if over_by <= 0.05 else "over_budget",
        "start_name": route.get("start_name"),
        "end_name": route.get("end_name"),
        "stop_names": [str(stop.get("name", "未命名地点")) for stop in stops if isinstance(stop, dict)],
        "stop_count": len(stops),
        "travel_duration_min": round(travel, 1),
        "stop_duration_min": round(dwell_total, 1),
        "per_stop_duration_min": round(dwell, 1),
        "total_duration_min": round(total, 1),
        "distance_m": round(distance),
        "time_budget_min": round(budget, 1),
        "over_by_min": round(over_by, 1),
        "opening_hours": "unknown",
        "estimate_note": "路上时间按当前路网和出行方式的速度模型估算；未计入排队、实际停留差异和地点开放状态。",
    }
    if hard_max_duration_s is not None:
        summary["hard_max_duration_min"] = round(hard_max_duration_s / 60, 1)
    if summary["status"] != "feasible":
        summary["next_step"] = "说明超出预算的分钟数，并询问用户是否增加时间或删减途经点；不要把这条路线作为满足预算的路线展示。"
        return summary, None

    route["itinerary"] = summary
    route["route_kind"] = "itinerary"
    route["travel_duration_min"] = round(travel, 1)
    route["stop_duration_min"] = round(dwell_total, 1)
    route["itinerary_total_duration_min"] = round(total, 1)
    route["time_budget_min"] = round(budget, 1)
    if isinstance(route.get("route_state"), dict):
        if execution_deadline is None:
            execution_deadline = planning_now + effective_budget * 60.0
        route["route_state"]["route_kind"] = "itinerary"
        route["route_state"]["itinerary"] = {
            "time_budget_min": round(requested_budget, 1),
            "stop_duration_min": round(dwell, 1),
            "deadline_epoch": execution_deadline,
        }
    route["route_verification"] = {
        **verification,
        "itinerary_budget": {
            "status": "pass", "verified_distance_m": round(measured, 1),
            "minimum_travel_min": minimum_travel,
            "reported_travel_min": round(travel, 1),
            "total_duration_min": round(total, 1),
            "time_budget_min": round(effective_budget, 1),
            "deadline_epoch": execution_deadline,
        },
    }
    route_artifact = dict(artifact) if isinstance(artifact, dict) else {}
    route_artifact["route"] = route
    route_artifact["route_kind"] = "itinerary"
    return summary, route_artifact
