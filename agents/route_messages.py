"""Formatting helpers for route and road-condition responses."""

import math
import re

_MODE_VERB = {"walk": "步行", "bike": "骑行", "drive": "开车"}


def _fmt_dist(m):
    if m is None:
        return None
    return f"{m / 1000:.1f} 公里" if m >= 1000 else f"{round(m)} 米"


def _build_route_message(route: dict) -> str:
    """路线工具成功后直接用结构化数据拼一句话，不再调 LLM（快且不会泄漏 DSML）。"""
    mode = route.get("mode", "walk")
    verb = _MODE_VERB.get(mode, "步行")
    s_name = route.get("start_name") or "起点"
    e_name = route.get("end_name") or "终点"
    length = route.get("recommended_length_m") or route.get("distance_m")
    dur = route.get("duration_min")
    shortest = route.get("shortest_length_m")
    shortest_dur = route.get("shortest_duration_min")

    intermediate_names = [
        str(leg.get("end_name")).strip()
        for leg in (route.get("legs") or [])[:-1]
        if isinstance(leg, dict) and leg.get("end_name")
    ]
    via_text = ""
    if intermediate_names:
        via_text = "经" + "、".join(intermediate_names[:3])
        if len(intermediate_names) > 3:
            via_text += f"等 {len(intermediate_names)} 处"
    head = f"已为你规划好从{s_name}{via_text}到{e_name}的{verb}路线"
    ld = _fmt_dist(length)
    if ld:
        head += f"，约 {ld}"
        if dur is not None:
            head += f"、{dur:g} 分钟"
    # 最短路线明显更短（>7%）才提示，地图上灰虚线可直接对比
    tail = ""
    if (
        route.get("shortest_baseline_feasible") is not False
        and shortest
        and length
        and shortest < length * 0.93
    ):
        sd = _fmt_dist(shortest)
        if sd:
            tail = f"最短路线约 {sd}"
            if shortest_dur is not None:
                tail += f"、{shortest_dur:g} 分钟"
            tail += "，地图灰虚线可对比"
    strategy = route.get("strategy") if isinstance(route.get("strategy"), dict) else {}
    if strategy.get("name") == "greenery":
        green_level = route.get("greenery_level_avg_recommended")
        green_ndvi = route.get("greenery_ndvi_avg_recommended")
        coverage = route.get("greenery_coverage_recommended")
        if isinstance(green_level, (int, float)) and isinstance(coverage, (int, float)):
            tail = (tail + "；" if tail else "") + (
                f"路侧绿量等级约 {green_level:.1f}/5"
                + (f"、NDVI 均值 {green_ndvi:.2f}" if isinstance(green_ndvi, (int, float)) else "")
                + f"，有效 NDVI 路段覆盖 {coverage:.0%}（静态遥感指标，非实时现场状态）"
            )
        else:
            tail = (tail + "；" if tail else "") + "当前路线缺少可用 NDVI 记录，绿意偏好无法核验"
    state = route.get("route_state") if isinstance(route.get("route_state"), dict) else {}
    return (
        head
        + "。"
        + (tail + "。" if tail else "")
        + _detour_feedback(route, state.get("original_query", ""))
    )


def _detour_feedback(route: dict, request: str) -> str:
    """Only compare with an independently verified direct route under the same snapshot."""
    if (
        not isinstance(route, dict)
        or not route.get("via")
        or not re.search(
            r"(?:绕行|绕路|绕远|多走).{0,8}(?:多少|多远|距离|几米|多长)|(?:多少|多远|几米).{0,6}(?:绕行|绕路|多走)",
            request or "",
        )
    ):
        return ""
    direct = route.get("direct_reference_length_m")
    total = route.get("recommended_length_m")
    if route.get("direct_reference_verified") is not True or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in (direct, total)
    ):
        return " 与不经途经点路线的距离差暂时无法核实。"
    delta = total - direct
    if abs(delta) < 0.5:
        detail = "没有增加路网距离"
    else:
        detail = ("多走" if delta > 0 else "少走") + "约 " + _fmt_dist(abs(delta))
    return f" 相比同条件下不经途经点的路线，{detail}；末端接驳距离未核实。"


def _road_condition_feedback(route: dict, request: str) -> str:
    if not re.search(
        r"路况|管制|封路|封闭|禁行|拥堵|积水|绕行|绕路|(?:能否|是否|能不能|可以).{0,4}(?:通行|走通)",
        request or "",
    ):
        return ""
    applied = route.get("road_conditions_applied")
    if type(applied) is not int:
        return " 本次未取得可核实的路况应用信息。"
    if not applied:
        return " 本次算路未应用生效路况记录；未覆盖路段仍需现场确认。"
    mode_label = {"walk": "步行", "bike": "骑行", "drive": "驾车"}.get(
        route.get("mode"), "本次出行方式"
    )
    mode_scope = (
        "本次各段出行方式" if route.get("road_condition_scope") == "multi_mode" else mode_label
    )
    message = f" 本次算路纳入 {applied} 条适用于{mode_scope}的生效路况记录。"
    overview = route.get("road_condition_overview")
    if not isinstance(overview, list) or not overview:
        return message
    labels = {"closure": "封闭", "slowdown": "缓行", "notice": "提醒"}
    id_counts = {}
    for event in overview:
        if (
            isinstance(event, dict)
            and isinstance(event.get("id"), (str, int))
            and not isinstance(event.get("id"), bool)
        ):
            identifier = event["id"]
            id_counts[identifier] = id_counts.get(identifier, 0) + 1
    along_ids = (
        {
            event["id"]
            for event in route.get("route_events", [])
            if isinstance(event, dict)
            and isinstance(event.get("id"), (str, int))
            and not isinstance(event.get("id"), bool)
            and isinstance(event.get("action"), str)
            and event.get("action") in {"notice", "slowdown"}
            and id_counts.get(event["id"]) == 1
        }
        if isinstance(route.get("route_events"), list)
        else set()
    )

    def is_along(event):
        identifier = event.get("id")
        return (
            isinstance(identifier, (str, int))
            and not isinstance(identifier, bool)
            and identifier in along_ids
            and event.get("action") in ("notice", "slowdown")
        )

    ordered = sorted(
        (event for event in overview if isinstance(event, dict)),
        key=lambda event: 0 if is_along(event) else 1,
    )
    items = []
    for event in ordered[:3]:
        name = event.get("name") if isinstance(event.get("name"), str) else "未命名路况"
        road = event.get("road_name") if isinstance(event.get("road_name"), str) else ""
        raw_action = event.get("action")
        action = labels.get(raw_action, "路况") if isinstance(raw_action, str) else "路况"
        modes = event.get("travel_modes")
        mode_text = (
            "、".join(
                {"walk": "步行", "bike": "骑行", "drive": "驾车"}[mode]
                for mode in modes
                if isinstance(mode, str) and mode in {"walk", "bike", "drive"}
            )
            if isinstance(modes, list)
            else ""
        )
        along = "沿途，" if is_along(event) else ""
        direction = event.get("direction")
        direction_text = (
            {"forward": "地图 A → B", "reverse": "地图 B → A", "both": "双向"}.get(direction)
            if isinstance(direction, str)
            else None
        )
        if "direction" in event and direction_text is None:
            direction_text = "方向未核实"
        items.append(
            f"{name}（{along}{road or '位置未标注'}，{action}{'，' + mode_text if mode_text else ''}"
            f"{'，影响方向：' + direction_text if direction_text else ''}）"
        )
    if items:
        omitted = max(0, applied - len(items))
        remainder = f"另有 {omitted} 条生效记录。" if omitted else ""
        caveat = (
            "这些记录与无法规划之间的关系尚未确认。"
            if route.get("no_route")
            else "这些记录不一定影响本路线。"
        )
        message += " 当前记录：" + "；".join(items) + "。" + remainder + caveat
    return message


def _build_route_comparison_message(comparison: dict) -> str:
    """Summarize a comparison without asking the model to restate its measurements."""
    start = comparison.get("start_name") or "起点"
    end = comparison.get("end_name") or "终点"
    verb = _MODE_VERB.get(comparison.get("mode", "walk"), "步行")
    alternatives = comparison.get("alternatives") or []
    unavailable = comparison.get("unavailable") or []
    if not alternatives:
        return f"目前无法生成从{start}到{end}的{verb}方案。请检查起终点和通行限制后再试。"
    message = (
        f"已比较从{start}到{end}的{verb}方案："
        f"{len(alternatives)} 种可用，{len(unavailable)} 种未能生成。"
        "距离和估算时间见下方；比较不会改变当前地图路线。"
    )
    return message


def _route_verification_failure_response(result, *, message, turns=0):
    verification = (result or {}).get("route_verification") if isinstance(result, dict) else None
    issues = set(verification.get("issues") or []) if isinstance(verification, dict) else set()
    if (
        isinstance(verification, dict)
        and verification.get("status") == "unknown"
        and issues == {"slope_evidence_unknown"}
    ):
        message = "部分路段缺少可核实的坡度信息，无法确认这条路线满足坡度要求；本次未展示新路线。"
        detail = ""
    else:
        detail = str((result or {}).get("message") or "") if isinstance(result, dict) else ""
    if detail:
        message += f"原因：{detail}"
    return {
        "response_kind": "chat",
        "message": message,
        "route": None,
        "route_kind": None,
        "candidates": None,
        "clarify": None,
        "suggestions": None,
        "turns": turns,
        "route_verification": verification,
    }


build_route_message = _build_route_message
road_condition_feedback = _road_condition_feedback
