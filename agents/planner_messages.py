"""Assemble model messages from stable planner context and user inputs."""
from __future__ import annotations

import json
import re
from pathlib import Path

from agents import knowledge, profile, tool_skills
from agents.preferences import route_preference_requested

_PROMPT_PATH = Path(__file__).parent / "prompts" / "agent_system.txt"
_system_prompt_cache = None


def load_system_prompt() -> str:
    global _system_prompt_cache
    if _system_prompt_cache is None:
        _system_prompt_cache = _PROMPT_PATH.read_text(encoding="utf-8")
    return _system_prompt_cache


def manual_map_start_ref(coord_start: dict) -> dict | None:
    if not isinstance(coord_start, dict) or coord_start.get("name") != "地图起点":
        return None
    try:
        lng, lat = float(coord_start.get("lng")), float(coord_start.get("lat"))
    except (TypeError, ValueError):
        return None
    if not (-180 <= lng <= 180 and -90 <= lat <= 90):
        return None
    return {"name": "地图起点", "type": "coord", "lng": lng, "lat": lat}


def build_messages(
    query: str,
    context: dict = None,
    history: list = None,
    coord_start: dict = None,
    coord_end: dict = None,
    uid: str = None,
    travel_mode: str = None,
    coord_waypoints: list = None,
    *,
    load_prompt=load_system_prompt,
    manual_start_ref=manual_map_start_ref,
) -> list:
    messages = [{"role": "system", "content": load_prompt()}]

    # 能力说明表（GeoSkill 式技能规范）：固定在提示词前段，利于前缀缓存
    messages.append({"role": "system", "content": tool_skills.build_skill_manifest()})

    # 任务卡知识注入（静态校园经验）
    knowledge_msg = knowledge.build_knowledge_message(query)
    if knowledge_msg:
        messages.append({"role": "system", "content": knowledge_msg})

    # 用户画像注入（动态个体偏好）
    active_task_request = (context or {}).get("active_task_request")
    preference_query = active_task_request if isinstance(active_task_request, str) and active_task_request.strip() else query
    if active_task_request and re.search(r"风景优先|景观优先|绿意优先|绿量|绿荫|平坦优先|少爬坡|少走坡|赏樱|赏花", query):
        preference_query = query
    allow_preferences = route_preference_requested(preference_query, context, history)
    if active_task_request and re.search(r"最短|赶时间|赶课|快一点|快点|尽快|直接到|不绕路|别绕路", query):
        allow_preferences = False
    profile_msg = profile.build_profile_message(uid) if allow_preferences else None
    if profile_msg:
        messages.append({"role": "system", "content": profile_msg})
    if not allow_preferences and re.search(r"从.{1,20}(?:到|去)|路线|怎么走|通勤|上课|宿舍", query):
        messages.append({"role": "system", "content":
                         "本次为普通通勤或距离优先请求。所有规划工具省略 weights，"
                         "由策略层执行纯最短路径 distance/slope/scenery=1.00/0.00/0.00。"
                         "目的地为景点、天气、任务卡和历史画像均不能改变这个策略。"})

    # 出行方式注入：前端切换了步行/骑行/驾车，LLM 应在 plan_route 等工具调用中设 mode
    if travel_mode and travel_mode in ("walk", "bike", "drive"):
        messages.append({
            "role": "system",
            "content": f"用户当前选择的出行方式为 {travel_mode}（步行/骑行/驾车）。"
                        f"调用 plan_route / plan_via_route 时 mode 参数请设为 '{travel_mode}'。"
                        f"除非用户在消息中明确说「骑车/开车/步行」覆盖，否则用此值。",
        })

    # GPS 定位或地图手选点注入：地图手选点是明确的路由端点，不只是当前位置提示。
    gps_lines = []
    for label, coord in (("起点（用户当前位置）", coord_start), ("终点", coord_end)):
        if isinstance(coord, dict) and coord.get("lng") is not None and coord.get("lat") is not None:
            if label.startswith("起点") and coord.get("name") == "地图起点":
                label = "起点（用户在地图上手动选定的起点）"
            elif label == "终点" and coord.get("name") == "地图终点":
                label = "终点（用户在地图上手动选定的终点）"
            gps_lines.append(
                f"- {label}: WGS-84 坐标 lng={coord['lng']}, lat={coord['lat']}"
                f"（必须将此点作为对应坐标端点传入）"
            )
    if gps_lines:
        messages.append({"role": "system", "content": "用户本次请求携带了可用于路线规划的精确坐标：\n"
            + "\n".join(gps_lines)})
    if manual_start_ref(coord_start):
        messages.append({"role": "system", "content":
            "用户已在地图上手动选定路线起点。若本轮文本没有明确写出另一个具体起点，"
            "无论需求写成‘去食堂’、‘去最近的食堂’等简略说法，都必须使用地图起点坐标规划，"
            "不能再询问用户当前在哪里。用户若在本轮明确指定了另一个起点，则以本轮文字为准。"})

    # 地图途经点注入：用户在地图上选的途经点坐标
    if isinstance(coord_waypoints, list) and coord_waypoints:
        wp_lines = []
        for i, wp in enumerate(coord_waypoints):
            if isinstance(wp, dict) and wp.get("lng") is not None and wp.get("lat") is not None:
                wp_lines.append(
                    f"- 途经点{i+1}: WGS-84 坐标 lng={wp['lng']}, lat={wp['lat']}"
                    f"（调用 plan_via_route 时按原顺序放入 via_points，使用"
                    f"{{name:'地图途经点{i+1}', type:'coord', lng:{wp['lng']}, lat:{wp['lat']}}}）"
                )
        if wp_lines:
            messages.append({
                "role": "system",
                "content": "用户在地图上按顺序标记了途经点，规划必须依次经过所有点；"
                           "调用 plan_via_route 时必须一次传入完整、有序的 via_points 数组：\n"
                           + "\n".join(wp_lines),
            })

    # 多轮历史（前端在 P4 接入；兼容旧 context.history 形态）
    history = history or (context or {}).get("history") or []
    for turn in history[-8:]:
        if not isinstance(turn, dict):
            continue
        role, content = turn.get("role"), turn.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)[:500]})
        elif turn.get("query"):  # 旧形态兼容
            messages.append({"role": "user", "content": str(turn["query"])})

    # 旧 context 的规划槽位（上一轮路线状态），供承接"换一条/从那里出发"
    if context:
        active_task_request = context.get("active_task_request")
        if isinstance(active_task_request, str) and active_task_request.strip():
            messages.append({
                "role": "system",
                "content": "当前正在继续同一个未完成任务。下一条用户消息是原始请求的引用，"
                           "末尾用户消息是对上次追问的回答或修正；保留原请求中的其他目标、"
                           "途经点、出行方式和硬约束，明确冲突时以本轮用户输入为准。"
                           "只有完成整项请求或继续追问尚缺的关键信息后才能结束。",
            })
            messages.append({"role": "user", "content": active_task_request.strip()[:500]})
        policy = context.get("context_policy")
        if policy:
            messages.append({"role": "system", "content": policy})
        slot = {k: context[k] for k in ("start", "end") if context.get(k)}
        if slot:
            messages.append({
                "role": "system",
                "content": "上一轮规划状态（供承接，不要复述）: " + json.dumps(slot, ensure_ascii=False),
            })

    messages.append({"role": "user", "content": query})
    return messages
