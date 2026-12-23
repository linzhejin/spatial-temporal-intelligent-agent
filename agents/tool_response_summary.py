"""整合多种工具结果，形成有来源依据的答复摘要。"""

import math
import re

from agents.route_messages import _build_route_message

def _mixed_evidence_summary(summary: str, *, route: dict | None, candidates: list | None,
                            place_results: list, resolved_results: list, last_tool_results: dict,
                            weather_result: dict | None, weather_failed: bool,
                            tools_used: set, query: str) -> str:
    """Deliver available tool evidence without retaining conflicting free-text road claims."""
    parts = []
    if route:
        parts.append(_build_route_message(route))
    if candidates:
        names = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            campus = item.get("campus")
            label = name.strip()[:100]
            if isinstance(campus, str) and campus.strip():
                label += f"（{campus.strip()[:40]}）"
            distance = item.get("distance_m")
            if distance is None:
                distance = item.get("network_distance_m")
            if (isinstance(distance, (int, float)) and not isinstance(distance, bool)
                    and math.isfinite(distance) and distance >= 0):
                label += f"（估算距离约 {distance:.0f} 米）"
            names.append(label)
        if names:
            parts.append("候选地点：" + "、".join(names) + "。")
        else:
            parts.append("已找到候选地点，但暂时无法整理名称。")
    described_poi_ids = set()
    for result in place_results:
        if not isinstance(result, dict) or result.get("error"):
            parts.append(str(result.get("message") or "地点详情暂时获取不到。")[:300]
                         if isinstance(result, dict) else "地点详情暂时获取不到。")
            continue
        if result.get("found") is False:
            parts.append(str(result.get("message") or "当前地点资料没有匹配结果。")[:300])
            continue
        place = result.get("place") if isinstance(result.get("place"), dict) else result
        name = str(place.get("name") or "地点")[:100]
        poi_id = place.get("poi_id") or place.get("id")
        if poi_id:
            described_poi_ids.add(str(poi_id))
        details = []
        for key, label in (("campus", "所在区域"), ("location", "位置"), ("description", "资料")):
            value = place.get(key)
            if isinstance(value, str) and value.strip():
                details.append(f"{label}：{value.strip()[:200]}")
        opening = place.get("opening_hours")
        opening_value = opening.get("value") if isinstance(opening, dict) else None
        if (isinstance(opening, dict) and opening.get("status") == "known" and opening_value
                and str(opening_value).strip().lower() not in {"unknown", "未知", "未登记"}):
            details.append(f"开放时间：{str(opening_value)[:100]}")
        elif isinstance(opening, dict):
            details.append("开放时间未登记")
        if re.search(r"无障碍|轮椅|坡道", query):
            access = place.get("accessibility")
            if isinstance(access, str) and access.strip().lower() not in {"", "unknown", "未知", "未登记"}:
                details.append(f"无障碍信息：{access.strip()[:100]}")
            else:
                details.append("无障碍情况未核实")
        parts.append(f"{name}：" + "；".join(details) + "。" if details else f"{name}：暂无可核对的详情。")
    for result in resolved_results:
        if isinstance(result, dict) and result.get("found") and isinstance(result.get("poi"), dict):
            poi = result["poi"]
            name = str(poi.get("name") or "名称未记录")[:100]
            poi_id = poi.get("poi_id") or poi.get("id")
            if not poi_id or str(poi_id) not in described_poi_ids:
                campus = str(poi.get("campus") or "")[:100]
                parts.append(f"已找到地点：{name}" + (f"（{campus}）" if campus else "") + "。")
                if poi_id:
                    described_poi_ids.add(str(poi_id))
        elif isinstance(result, dict):
            parts.append(str(result.get("message") or "当前地点资料没有匹配结果。")[:300])
    labels = {"plan_route": "路线规划", "plan_via_route": "途经路线规划", "plan_tour": "游览路线规划",
              "plan_itinerary": "行程规划", "plan_multimodal_route": "分段路线规划",
              "search_poi_candidates": "地点查找", "find_reachable_places": "地点查找"}
    for (tool_name, _identity), result in last_tool_results.items():
        if tool_name in labels and isinstance(result, dict) and result.get("error"):
            parts.append(f"{labels[tool_name]}未完成：{str(result.get('message') or '服务暂不可用')[:200]}。")
    if "get_weather" in tools_used:
        if weather_result:
            description = weather_result["weather"]
            temperature = weather_result.get("temperature")
            if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
                description += f"、{temperature:g}°C"
            parts.append(f"天气参考：{description}。")
            advice = weather_result.get("advice")
            if isinstance(advice, str) and advice.strip():
                parts.append(advice.strip())
        elif weather_failed:
            parts.append("天气暂时获取不到。")
    supported = {"list_road_conditions", "get_weather", "get_place_details", "resolve_poi", "suggest_followup",
                 "plan_route", "plan_via_route", "plan_tour", "plan_itinerary", "plan_multimodal_route",
                 "search_poi_candidates", "find_reachable_places"}
    if tools_used - supported or (not parts and tools_used - {"list_road_conditions", "suggest_followup"}):
        parts.append("其他查询结果暂无法可靠整理，请单独询问。")
    if summary:
        parts.append(summary)
    return "\n".join(parts)
