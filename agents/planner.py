"""珞珈智行 — Agent 规划器（Plan-Act-Observe 循环）。

v2 全 Agent 架构的唯一入口：所有用户输入（含明确 A→B、闲聊、天气、路况）
都进入本循环，由 LLM 决策调用工具或直接回答。

护栏：
- 轮次上限 MAX_TURNS、总时长 TIME_BUDGET_S（gunicorn timeout 60s 内留余量）
- 工具参数/执行失败 → 错误信息回注，LLM 自我修正
- LLM API 故障 → 抛 PlannerError，由 routes.py 落回旧管道（停电保险）
"""

import logging
import re
import time
from collections.abc import Callable
from copy import deepcopy
from functools import partial

import httpx

import config
from agents import tools as agent_tools
from agents import planner_activity_request
from agents import planner_messages
from agents import planner_execution
from agents import planner_weather
from agents import planner_route_preflight
from agents import planner_response
from agents import place_route_flow
from agents import place_route_continuation
from agents import planner_place_request
from agents.place_route_edit_flow import explicit_route_edit as _explicit_route_edit
from agents.planner_tool_runtime import PlannerToolRuntime
from agents import place_route_validation
from agents.place_route_flow import (
    _combined_place_route,  # noqa: F401 - retained as a planner compatibility helper.
    _join_leg_paths,  # noqa: F401 - retained as a planner compatibility helper.
    _place_replan_notice,
    _replan_changed_place_route,
    _route_message_with_detour,  # noqa: F401 - retained as a planner compatibility helper.
)
from agents.place_route_validation import (
    _place_route_join_issue,
    _place_tool_constraints,
    _place_strategy_signature,  # noqa: F401 - retained as a planner compatibility helper.
    _place_route_constraint_issue,
    _place_route_snapshot_issue,
)
from agents.place_request import (
    _explicit_place_strategy,
    _place_goal_clauses,
    _explicit_global_place_strategy,
    _has_stage_scoped_place_goal,  # noqa: F401 - retained as a planner compatibility helper.
    _requested_recommendation_limit,  # noqa: F401 - retained as a planner compatibility helper.
    _place_candidate_limit,
    _place_candidate_radius_m,
    _candidate_snapshot_rows,
    _place_request_state,
    _ordered_spatial_reference_unverified,
)
from agents import experience, provenance, reflection
from agents.preferences import detect_strategy_hint, route_preference_requested
from agents.replan_request import build_replan_tool_request as _replan_tool_request
from agents.route_messages import (
    _build_route_message,
    _detour_feedback,  # noqa: F401 - retained as a planner compatibility helper.
    _road_condition_feedback,
    _route_verification_failure_response,
)
from agents.vision_feedback import (
    _vision_condition_summary,  # noqa: F401 - retained as a planner compatibility helper.
)
from agents.timings import normalize_timings

logger = logging.getLogger(__name__)

_NAMED_VIA_RE = re.compile(
    r"^(?:请|带我|帮我)?\s*(?:从(?P<start>.+?))?"
    r"(?:途经|经过|经由|经)(?P<via>.+?)(?:去|到)"
    r"(?P<end>[^，,。]+)"
)

MAX_TURNS = 6
TIME_BUDGET_S = 40.0
LLM_MAX_TOKENS = 800

# 核验失败后的定向修正预算（反思-重规划）。次数上限之外，仍受 MAX_TURNS 与
# TIME_BUDGET_S 双重约束：剩余轮次不足或剩余时间不够一次 LLM 往返时不再重试。
MAX_REFLECTION_ATTEMPTS = 2
_REFLECTION_MIN_BUDGET_S = 8.0

class PlannerError(Exception):
    """LLM 层面的故障（网络/鉴权/限流），触发路由层兜底。"""


_load_system_prompt = planner_messages.load_system_prompt
_manual_map_start_ref = planner_messages.manual_map_start_ref


def _build_messages(query: str, context: dict = None, history: list = None,
                    coord_start: dict = None, coord_end: dict = None,
                    uid: str = None, travel_mode: str = None,
                    coord_waypoints: list = None) -> list:
    return planner_messages.build_messages(
        query,
        context,
        history,
        coord_start,
        coord_end,
        uid,
        travel_mode,
        coord_waypoints,
        load_prompt=_load_system_prompt,
        manual_start_ref=_manual_map_start_ref,
    )


def _make_client():
    from openai import OpenAI
    return OpenAI(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        # Some supported runtimes cannot decode Brotli responses from this API.
        default_headers={"Accept-Encoding": "gzip, deflate"},
        # 循环内每次调用给 25s read；总时长由 TIME_BUDGET_S 兜底
        timeout=httpx.Timeout(connect=5.0, read=25.0, write=10.0, pool=5.0),
        # SDK 默认会对超时自动重试；两次 25 秒重试可耗尽任务截止时间。
        max_retries=0,
    )


# DeepSeek 偶发把内部 DSML 工具调用标记当纯文本吐出，必须剥掉，绝不能进前端
_DSML_RE = re.compile(r"<\s*[｜|]{2,}\s*DSML[\s\S]*", re.IGNORECASE)


def _sanitize_message(text: str) -> str:
    if not text:
        return ""
    return _DSML_RE.split(text)[0].strip()


def _add_combined_direct_reference(route: dict, legs: list[dict], request: str, uid) -> None:
    """Preserve planner hooks while delegating route checks to the flow module."""
    hooks = place_route_flow.PlaceFlowHooks(
        route_join_issue=_place_route_join_issue,
        route_constraint_issue=_place_route_constraint_issue,
        route_snapshot_issue=_place_route_snapshot_issue,
        replan_changed=_replan_changed_place_route,
    )
    return place_route_flow._add_combined_direct_reference(route, legs, request, uid, hooks=hooks)

def _named_via_request(text: str) -> dict | None:
    """Recognize an explicit, single named stop before the destination."""
    match = _NAMED_VIA_RE.match((text or "").strip())
    if not match:
        return None
    via = match.group("via").strip()
    end = re.split(r"\s*(?:不走|避开|顺便|同时|查天气)", match.group("end"), maxsplit=1)[0].strip()
    if not via or not end or re.search(r"、|和|及|再经|途经|经过", via):
        return None
    if any(agent_tools.is_open_ended_activity_stop(point) for point in (via, end)):
        return None
    return {"start": (match.group("start") or "").strip(), "via": via, "end": end}


def _explicit_start_name(query: str) -> str | None:
    """Return a clearly named origin so a map-selected start does not override it."""
    text = (query or "").strip()
    field = re.search(r"(?:起点|出发地)(?:设为|是|为|在|[:：])\s*([^，,。；;]+)", text)
    if field:
        name = field.group(1).strip()
        return name if name and not agent_tools.is_deictic_origin(name) else None

    # Common conversational form: “我在教五这边，帮我导航到图书馆”.
    located = re.search(r"(?:^|[，,。；;\s])我(?:现在)?在\s*([^，,。；;]{1,40})", text)
    if located:
        name = re.split(r"(?:出发|前往|去|到|帮我|请你|规划|导航|带我)",
                        located.group(1), maxsplit=1)[0].strip()
        name = re.sub(r"(?:这边|附近|旁边|周围|一带)$", "", name).strip()
        if name and name not in {"我这", "我这里", "我这边", "这里", "当前位置", "当前"} \
                and not agent_tools.is_deictic_origin(name):
            return name

    from_match = re.search(
        r"(?:从|由)\s*([^，,。；;]{1,30}?)\s*(?:出发|到|去|前往)", text
    )
    if from_match:
        name = from_match.group(1).strip()
        if name and name not in {"我这", "我这里", "我的位置", "当前位置", "地图起点"} \
                and not agent_tools.is_deictic_origin(name):
            return name
        if name == "地图起点":
            return name
        return None

    direct_match = re.match(r"^([^，,。；;]{2,20}?)\s*(?:到|至|去|前往)", text)
    if not direct_match:
        return None
    name = direct_match.group(1).strip()
    # Bare imperative/request lead-ins are not place names. Without this guard,
    # phrases such as “带我去最近的食堂” look like an origin named “带我”.
    if re.match(
        r"^(?:我想|想要|我要|我希望|帮我|帮忙|请帮我|请你|请问|请|麻烦|带我|带我们|带您|送我|给我|推荐我|现在)",
        name,
    ):
        return None
    return name if name and not agent_tools.is_deictic_origin(name) else None


def _asks_for_origin(question: str) -> bool:
    """Identify a clarification that asks only for a route origin."""
    text = (question or "").strip()
    if not text or re.search(r"终点|目的地|要去哪里|去哪(?:里)?|想去的地点", text):
        return False
    return bool(re.search(
        r"起点|出发地|从哪(?:里)?(?:出发|开始)|你(?:现在)?在哪(?:里)?|当前位置|从哪里出发",
        text,
    ))


def _continuation_start(query: str) -> str:
    text = (query or "").strip().strip("，,。")
    match = re.fullmatch(r"(?:从|我在|起点(?:是|在)?)(.+?)(?:出发)?", text)
    if match:
        return match.group(1).strip()
    if text and len(text) <= 30 and not re.search(r"[？?]|路线|天气|介绍|查询|去|到", text):
        return text
    return ""


def _place_candidate_constraints(requested: dict, legs: list[dict], *, dependencies=None,
                                 search_anchor=None, start=None) -> dict:
    """Keep planner-level validation hooks available to existing callers and tests."""
    return place_route_validation._place_candidate_constraints(
        requested, legs, dependencies=dependencies, search_anchor=search_anchor, start=start,
        tool_constraints=_place_tool_constraints,
        snapshot_issue=_place_route_snapshot_issue,
        route_constraint_issue=_place_route_constraint_issue,
    )


def _verified_continuation_start(prefix: str, full_query: str, route: dict, coord_start, coord_end, travel_mode):
    """Compatibility wrapper for verified continuation endpoint resolution."""
    return place_route_continuation.verified_continuation_start(
        prefix,
        full_query,
        route,
        coord_start,
        coord_end,
        travel_mode,
        explicit_start_name=_explicit_start_name,
    )


def _recheck_route_candidate_stage(query, route, coord_start, coord_end, travel_mode, uid, execute_tool,
                                   task_revision=None):
    """Compatibility wrapper for ordered next-stop validation and lookup."""
    return place_route_continuation.recheck_route_candidate_stage(
        query,
        route,
        coord_start,
        coord_end,
        travel_mode,
        uid,
        execute_tool,
        task_revision=task_revision,
        explicit_start_name=_explicit_start_name,
        candidate_constraints=_place_candidate_constraints,
    )

def _selected_candidate_from_text(query: str, candidate_poi_ids: list[str],
                                 candidate_places: list[dict] | None = None) -> str | None:
    """Accept a clear spoken choice only from the current candidate list."""
    candidate_ids = set(candidate_poi_ids)
    if not candidate_ids:
        return None
    choices = []
    for candidate in candidate_places or []:
        if not isinstance(candidate, dict) or candidate.get("poi_id") not in candidate_ids:
            continue
        names = [candidate.get("name"), *(candidate.get("aliases") or [])]
        choices.extend((str(name).strip(), candidate["poi_id"]) for name in names
                       if name and len(str(name).strip()) >= 3)
    for poi in agent_tools.load_pois():
        if poi.get("id") not in candidate_ids:
            continue
        names = [poi.get("name"), *(poi.get("aliases") or [])]
        choices.extend((str(name).strip(), poi["id"]) for name in names
                       if name and len(str(name).strip()) >= 3)
    for clause in re.split(r"[，,。；;]|然后|接着|随后|最后", query or ""):
        clause = clause.strip()
        if not clause:
            continue
        # A bare name or an affirmative selection is a choice. A rejected
        # candidate mentioned in the same sentence is not.
        matches = set()
        for name, poi_id in choices:
            if name not in clause:
                continue
            before = clause[:clause.find(name)]
            if re.search(r"(?:不(?:要|想)?去|别去|不是|排除)\s*$", before):
                continue
            affirmative = re.search(
                r"(?:就去|还是去|改为|换成|选(?:择)?|要去|去|定)\s*$", before,
            )
            if clause == name or (affirmative and not clause.endswith(("吗", "？", "?"))):
                matches.add(poi_id)
        if len(matches) == 1:
            return matches.pop()
        if len(matches) > 1:
            return None
    return None


def _explicit_named_place_choice(query: str) -> str | None:
    """Extract a short affirmative choice, leaving categories and questions alone."""
    text = str(query or "").strip()
    if not text or text.endswith(("吗", "么", "？", "?")):
        return None
    text = text.rstrip("。！! ")
    clauses = [part.strip() for part in re.split(r"[，,；;]", text)]
    if len(clauses) > 1:
        correction = r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶|陡坡)|避坡|少爬坡|步行|走路|骑行|骑车|开车|驾车|(?:全程)?(?:风景优先|绿意优先|平坦优先|最短路线|最短路径)"
        if not all(re.fullmatch(correction, part) for part in clauses[1:]):
            return None
        text = clauses[0]
    match = re.fullmatch(
        r"(?:(?:我(?:想|要)?|那就|那|还是|就)\s*)?"
        r"(?:去|到|前往|选(?:择)?|换成|换到|换去|改成|改去|改到)\s*"
        r"([^，,。；;！!？?]{2,60}?)(?:吧|就好|就行)?", text,
    )
    if not match:
        return None
    name = match.group(1).strip()
    generic = {"这个", "这个地点", "那个", "那个地点", "这里", "那里", "第一个", "第二个",
               "食堂", "餐厅", "快餐", "吃饭", "跑步", "运动", "操场", "运动场", "球场",
               "篮球场", "足球场", "羽毛球场", "图书馆", "自习室", "超市",
               "风景优先", "绿意优先", "平坦优先", "最短路线", "最短路径", "全程风景优先", "全程绿意优先", "全程平坦优先",
               "全程最短路线", "全程最短路径", "步行", "走路", "骑行", "骑车", "驾车", "开车",
               "不走台阶", "避开台阶", "不走楼梯", "避开陡坡"}
    return name if name and name not in generic else None


def _exact_local_place_choices(name: str) -> list[dict]:
    from spatial.poi import _normalize_poi_query

    target = _normalize_poi_query(name)
    return [poi for poi in agent_tools.load_pois()
            if target and any(_normalize_poi_query(value) == target
                              for value in [poi.get("name"), *(poi.get("aliases") or [])])]


def _apply_place_request_correction(saved: dict, query: str) -> dict:
    """Keep unanswered slots while applying only explicit current-turn changes."""
    from agents.parser import detect_travel_mode

    updated = deepcopy(saved)
    mode, explicit_mode = detect_travel_mode(query)
    if explicit_mode:
        updated["mode"] = mode
    strategy = (_explicit_global_place_strategy("，".join(_place_goal_clauses(query, saved)))
                if saved.get("pending_slot") == "selection" and saved.get("completed_legs")
                else _explicit_place_strategy(query))
    if strategy:
        updated["strategy"] = strategy
    constraints = dict(updated.get("constraints") or {})
    if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", query):
        constraints["avoid_steps"] = True
    elif re.search(r"(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)|不(?:用|需要)避开(?:楼梯|台阶)", query):
        constraints["avoid_steps"] = False
    if re.search(r"避坡|少爬坡|不想爬坡|避开陡坡", query):
        constraints["avoid_slope"] = True
    elif re.search(r"不(?:用|需要)(?:再)?避(?:开)?(?:陡坡|坡)|可以(?:爬|走)(?:坡|陡坡)", query):
        constraints["avoid_slope"] = False
    updated["constraints"] = constraints
    return updated


def _place_activity_revision(saved: dict | None, query: str):
    """Extract an explicit change to a pending activity, not a route edit.

    Only the positive replacement after the last change verb is interpreted:
    the old, explicitly rejected category must not leak into the new search.
    Unrecognized replacements stay unresolved instead of silently retaining
    the prior candidates.
    """
    if not isinstance(saved, dict) or saved.get("pending_slot") != "selection":
        return None
    dining = {"meal", "canteen_meal", "restaurant_meal", "fast_food"}
    is_dining = bool(dining.intersection(saved.get("activities") or []))
    if not saved.get("completed_legs") and not (
            is_dining and (saved.get("start") or saved.get("search_anchor"))):
        return None
    text = str(query or "").strip()
    matches = list(re.finditer(r"(?:改成|改为|换成|换为|换去)", text))
    if not matches:
        if not is_dining:
            return None
        rejected = re.search(r"(?:不想|不愿意|不吃|不去|不选|不要|别去|别吃)"
                             r"(?:去|吃|选|找|在)?(?:食堂|餐厅|快餐)", text)
        if not rejected:
            return None
        explicit_pair = re.fullmatch(
            r"(?:我)?(?:不想|不愿意|不吃|不去|不选|不要|别去|别吃)"
            r"(?:去|吃|选|找|在)?(?P<old>食堂|餐厅|快餐)(?:了)?[，,；;]"
            r"(?:但|不过|我)?(?:想要|想|要|还是)(?:去|吃|找|选|选择)?"
            r"(?P<new>食堂|餐厅|快餐)(?:吧|就好|就行|即可)?[。！!？?]?",
            re.sub(r"\s+", "", text),
        )
        if not explicit_pair or explicit_pair.group("old") == explicit_pair.group("new"):
            return text, None
        replacement = explicit_pair.group("new")
        intent = agent_tools.resolve_activity_query(replacement)
        return (replacement, intent) if intent and intent.get("status") == "resolved" else (text, None)
    replacement = re.split(r"[，,。；;！？?!]", text[matches[-1].end():], maxsplit=1)[0].strip()
    if not replacement:
        return None
    if re.match(r"^(?:全程)?(?:风景优先|景观优先|平坦优先|最短(?:路径|路线|路程)?)", replacement):
        return (replacement, None) if len(matches) > 1 else None
    # These edits belong to the existing route/constraint update path.
    if re.search(r"^(?:步行|走路|骑行|骑车|开车|驾车|不走台阶|避开台阶|少爬坡)", replacement):
        return (replacement, None) if len(matches) > 1 else None
    prefix = re.sub(r"[\s，,；;、]+", "", text[:matches[0].start()])
    tail = text[matches[-1].end():].strip().rstrip("。！？?!")
    safe_prefix = re.fullmatch(
        r"(?:(?:只|仅)?(?:把|将)?(?:当前|下一站|刚才的)?(?:用餐|吃饭|餐饮|午餐|晚餐|"
        r"餐厅|食堂|快餐)?|(?:我)?(?:不想吃|不想去|不吃|不去|不选|不要|别去)(?:食堂|餐厅|快餐)(?:了)?)", prefix,
    )
    safe_target = re.fullmatch(
        r"(?:(?:去|找|吃|选|选择|附近的?|一家|一个|家|个)\s*)*"
        r"(?:食堂|餐厅|快餐|快餐店|小吃|小吃店)(?:吧|就好|就行|即可)?", tail,
    )
    # This path edits only the current dining stage. More complex utterances
    # need clarification, not partial interpretation of a later clause.
    if len(matches) != 1 or not safe_prefix or not safe_target:
        return replacement, None
    intent = agent_tools.resolve_activity_query(replacement)
    if not intent or intent.get("status") != "resolved":
        return replacement, None
    if not is_dining or not dining.intersection(intent.get("activities") or []):
        return replacement, None
    return replacement, intent


def _response_verification(response: dict) -> dict | None:
    """取响应里的核验报告：失败响应挂在顶层，成功路线随路线包一起返回。"""
    if not isinstance(response, dict):
        return None
    report = response.get("route_verification")
    if isinstance(report, dict):
        return report
    route = response.get("route")
    if isinstance(route, dict):
        nested = route.get("route_verification")
        if isinstance(nested, dict):
            return nested
    return None


def _record_experience_sample(query: str, response: dict) -> None:
    """把一次完成的编排沉淀为经验样本（best-effort）。

    只登记实际发生过工具调用的编排。成功判定从严：
    - 候选类结果：只要产出了候选即算成功（候选不涉及路线核验）；
    - 路线类结果：必须路线存在且核验状态为 pass；
    - 其余（澄清/闲聊/核验失败）：记为失败样本，蒸馏时据此拉低置信度。
    """
    if not isinstance(response, dict):
        return
    try:
        activities = ((response.get("provenance") or {}).get("tool_activities") or [])
        if not activities:
            return
        verification = _response_verification(response)
        status = verification.get("status") if isinstance(verification, dict) else None
        has_route = response.get("route") is not None
        success = bool(response.get("candidates")) or (has_route and status == "pass")
        experience.record_run(
            query, activities, success=success, verification_status=status,
        )
    except Exception:
        # 经验沉淀是旁路观测，任何失败都不得影响主链路响应
        logger.warning("经验沉淀失败（忽略）", exc_info=True)


def _mentions_multiple_place_modes(query: str) -> bool:
    return sum(bool(re.search(pattern, str(query or "")))
               for pattern in (r"步行|走路", r"骑行|骑车", r"驾车|开车")) > 1


def _is_ordered_activity_origin_answer(query: str) -> bool:
    """Recognize a narrow origin answer without discarding other preferences."""
    if _mentions_multiple_place_modes(query):
        return False
    match = re.fullmatch(r"(?:我(?:现在)?在|(?:我)?从|由)[^，,。；;]{1,40}[，,。；;](.*)",
                         str(query or "").strip())
    if not match:
        bare = re.fullmatch(r"(?:我(?:现在)?在|(?:我)?从|由)([^，,。；;！？!?]{1,40})",
                            str(query or "").strip())
        if not bare:
            return False
        poi, alternatives = agent_tools.find_poi_ambiguous(bare.group(1).strip())
        return bool(poi and not alternatives and bare.group(1).strip() in
                    {str(poi.get("name") or ""), *(str(a) for a in poi.get("aliases") or [])})
    tail = re.sub(
        r"步行|走路|骑行|骑车|驾车|开车|全程|"
        r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)|"
        r"避坡|少爬坡|不想爬坡|避开陡坡",
        "", match.group(1),
    )
    return not tail.strip(" ，,。；;、！! ")


def _is_supported_ordered_activity_request(query: str) -> bool:
    """Do not silently discard requirements outside this narrow continuation."""
    if _mentions_multiple_place_modes(query):
        return False
    remaining = re.sub(
        r"打乒乓球|打羽毛球|打篮球|踢足球|乒乓球|羽毛球|篮球|足球|跑步|游泳|健身|"
        r"快餐店|快餐|食堂|餐厅|吃东西|吃饭|用餐|干饭|"
        r"不要走(?:楼梯|台阶)|不走(?:楼梯|台阶)|避开(?:楼梯|台阶|陡坡)|"
        r"绕开(?:楼梯|台阶)|不想爬坡|少爬坡|避坡|"
        r"我想|我要|帮我|为我|我|想|请|先|然后|接着|随后|之后|再|去|到|"
        r"风景优先|景观优先|平坦优先|最短路径|"
        r"步行|走路|骑行|骑车|驾车|开车|全程|规划|安排|一条|一份|一个|条|"
        r"路线|行程|计划|的",
        "", str(query or ""),
    )
    return not remaining.strip(" \t\r\n，,。；;、！？!? ")


def run_agent(query: str, context: dict = None, history: list = None,
              coord_start: dict = None, coord_end: dict = None,
              uid: str = None, travel_mode: str = None,
              coord_waypoints: list = None,
              proof_identity: dict = None,
              tool_trace_callback: Callable[[dict], None] | None = None,
              bind_task_callback: Callable[..., dict] | None = None,
              read_result_callback: Callable[..., dict] | None = None,
              deadline_monotonic: float | None = None) -> dict:
    """Agent 主循环。

    Returns:
        {
            "response_kind": "route" | "candidates" | "clarify" | "chat",
            "message": str,            # 给用户的最终自然语言答复
            "route": dict | None,      # plan_route/plan_via_route/plan_tour 的完整路径包
            "route_kind": "direct" | "via" | "tour" | None,
            "candidates": list | None, # search_poi_candidates 结果
            "clarify": {"question", "options"} | None,
            "turns": int,              # 实际 LLM 轮次（观测用）
        }

    Raises:
        PlannerError: LLM API 不可用（调用方落回旧管道）
    """
    from agents.dialogue import model_dialogue_enabled, run_dialogue
    dialogue_mode = model_dialogue_enabled()

    # 溯源记录：与 tool_trace_callback 同源，另存一份 run 级 PROV 记录。
    # 这里是唯一的采集点，下游（PG 事件 / 管理端点）共用同一份数据。
    _external_tool_trace = tool_trace_callback
    _provenance = provenance.ProvenanceRecorder(
        query,
        uid=uid,
        model=getattr(config, "LLM_MODEL", None),
        temperature=0.2 if dialogue_mode else 0.0,
        tool_names=sorted(set(agent_tools.TOOL_NAMES) | ({
            "update_task", "present_places", "search_web", "read_web_page",
        } if dialogue_mode else set())),
        has_gps=isinstance(coord_start, dict) or isinstance(coord_end, dict),
        has_waypoints=isinstance(coord_waypoints, list) and bool(coord_waypoints),
        task_revision=(context or {}).get("task_revision")
        if isinstance(context, dict) else None,
    )
    tool_runtime = PlannerToolRuntime(
        execute_backend=lambda name, args, tool_context: agent_tools.execute_tool(
            name, args, tool_context
        ),
        provenance_recorder=_provenance,
        external_trace_callback=tool_trace_callback,
        context=context,
        proof_identity=proof_identity,
    )
    tool_trace_callback = tool_runtime.trace
    execute_tool = tool_runtime.execute

    if dialogue_mode:
        response = run_dialogue(
            query, context=context, history=history, coord_start=coord_start,
            coord_end=coord_end, coord_waypoints=coord_waypoints,
            travel_mode=travel_mode, uid=uid, execute_tool=execute_tool,
            client_factory=_make_client, trace=tool_trace_callback,
            bind_task=bind_task_callback, read_result=read_result_callback, deadline_monotonic=deadline_monotonic,
        )
        response["provenance"] = _provenance.finish(
            response_kind=response.get("response_kind"), turns=response.get("turns"),
            artifact_kinds=[key for key in ("route", "candidates", "clarify") if response.get(key)],
            verification_status=((response.get("route") or {}).get("route_verification") or {}).get("status"),
        )
        return response

    route_weather = partial(
        planner_weather.fetch_requested_weather,
        uid=uid,
        execute_tool=execute_tool,
    )
    add_route_weather = planner_weather.add_route_weather
    from agents.context_builder import named_destination_followup
    from agents.parser import detect_travel_mode

    preflight_response = planner_route_preflight.handle_route_preflight(
        query,
        context,
        coord_start=coord_start,
        coord_end=coord_end,
        coord_waypoints=coord_waypoints,
        travel_mode=travel_mode,
        uid=uid,
        dependencies=planner_route_preflight.PlannerRoutePreflightDependencies(
            max_via_points=agent_tools._MAX_VIA_POINTS,
            route_weather=route_weather,
            execute_tool=execute_tool,
            normalize_timings=normalize_timings,
            build_route_message=_build_route_message,
            road_condition_feedback=_road_condition_feedback,
            route_verification_failure_response=_route_verification_failure_response,
            add_route_weather=add_route_weather,
            named_destination_followup=named_destination_followup,
            explicit_start_name=_explicit_start_name,
            continuation_start=_continuation_start,
            recommendation_near_reference_from_text=(
                agent_tools.recommendation_near_reference_from_text
            ),
            ordered_via_request=agent_tools.ordered_via_request,
            named_via_request=_named_via_request,
            find_poi_ambiguous=agent_tools.find_poi_ambiguous,
            place_request_state=_place_request_state,
            detect_strategy_hint=detect_strategy_hint,
            explicit_route_edit=_explicit_route_edit,
            replan_tool_request=_replan_tool_request,
            ordered_spatial_reference_unverified=_ordered_spatial_reference_unverified,
        ),
    )
    if preflight_response is not None:
        return preflight_response

    def current_coordinate_start():
        if not isinstance(coord_start, dict):
            return None
        try:
            lng, lat = float(coord_start.get("lng")), float(coord_start.get("lat"))
        except (TypeError, ValueError):
            return None
        if not (-180 <= lng <= 180 and -90 <= lat <= 90):
            return None
        return {"type": "coord", "name": coord_start.get("name") or "我的位置",
                "lng": lng, "lat": lat}

    def explicit_place_start(text):
        name = agent_tools.recommendation_origin_from_text(text)
        if not name:
            return None
        poi, alternatives = agent_tools.find_poi_ambiguous(name)
        if poi and not alternatives:
            return {"type": "poi", "name": poi["name"]}
        if alternatives:
            return {"ambiguous_name": name, "alternatives": alternatives[:5]}
        return {"type": "poi", "name": name}

    flow_hooks = place_route_flow.PlaceFlowHooks(
        route_join_issue=_place_route_join_issue,
        route_constraint_issue=_place_route_constraint_issue,
        route_snapshot_issue=_place_route_snapshot_issue,
        replan_changed=_replan_changed_place_route,
    )
    with_next_place_stage = partial(
        place_route_flow._with_next_place_stage, proof_identity=proof_identity, query=query, uid=uid,
        execute_tool=execute_tool, context=context, hooks=flow_hooks,
    )

    place_request_result = planner_place_request.prepare_place_request(
        query,
        context,
        uid=uid,
        coord_start=coord_start,
        travel_mode=travel_mode,
        hooks=planner_place_request.PlannerPlaceRequestHooks(
            tools=agent_tools,
            apply_place_request_correction=_apply_place_request_correction,
            selected_candidate_from_text=_selected_candidate_from_text,
            explicit_named_place_choice=_explicit_named_place_choice,
            place_activity_revision=_place_activity_revision,
            exact_local_place_choices=_exact_local_place_choices,
            place_candidate_constraints=_place_candidate_constraints,
            place_candidate_radius_m=_place_candidate_radius_m,
            place_candidate_limit=_place_candidate_limit,
            candidate_snapshot_rows=_candidate_snapshot_rows,
            execute_tool=execute_tool,
            place_request_state=_place_request_state,
            tool_constraints=_place_tool_constraints,
            explicit_strategy=_explicit_place_strategy,
            normalize_timings=normalize_timings,
            build_route_message=_build_route_message,
            road_condition_feedback=_road_condition_feedback,
            place_replan_notice=_place_replan_notice,
            replan_changed_place_route=_replan_changed_place_route,
            with_next_place_stage=with_next_place_stage,
            current_coordinate_start=current_coordinate_start,
            explicit_place_start=explicit_place_start,
        ),
    )
    if place_request_result.response is not None:
        return place_request_result.response
    original_request = place_request_result.original_request
    place_request = place_request_result.place_request
    activity_revision = place_request_result.activity_revision
    recommendation_query = place_request_result.recommendation_query

    activity_request_result = planner_activity_request.prepare_activity_request(
        query,
        context,
        original_request=original_request,
        recommendation_query=recommendation_query,
        place_request=place_request,
        activity_revision=activity_revision,
        coord_start=coord_start,
        coord_end=coord_end,
        travel_mode=travel_mode,
        uid=uid,
        hooks=planner_activity_request.PlannerActivityRequestHooks(
            tools=agent_tools,
            explicit_place_start=explicit_place_start,
            current_coordinate_start=current_coordinate_start,
            place_request_state=_place_request_state,
            candidate_limit=_place_candidate_limit,
            candidate_radius_m=_place_candidate_radius_m,
            candidate_constraints=_place_candidate_constraints,
            candidate_snapshot_rows=_candidate_snapshot_rows,
            execute_tool=execute_tool,
            build_route_message=_build_route_message,
            road_condition_feedback=_road_condition_feedback,
            detect_strategy_hint=detect_strategy_hint,
            normalize_timings=normalize_timings,
            route_weather=route_weather,
            add_route_weather=add_route_weather,
            with_next_place_stage=with_next_place_stage,
            is_ordered_activity_origin_answer=_is_ordered_activity_origin_answer,
            is_supported_ordered_activity_request=_is_supported_ordered_activity_request,
            detect_travel_mode=detect_travel_mode,
        ),
    )
    if activity_request_result.response is not None:
        return activity_request_result.response
    travel_mode = activity_request_result.travel_mode

    if not config.DEEPSEEK_API_KEY:
        raise PlannerError("DEEPSEEK_API_KEY 未配置")

    started = time.monotonic()
    client = _make_client()
    messages = _build_messages(
        query,
        context,
        history,
        coord_start,
        coord_end,
        uid=uid,
        travel_mode=travel_mode,
        coord_waypoints=coord_waypoints,
    )

    active_task_request = (context or {}).get("active_task_request")
    if not isinstance(active_task_request, str):
        active_task_request = ""
    # A clarification answer is still part of the original route request.
    preference_query = active_task_request or query
    if active_task_request and re.search(r"风景优先|景观优先|绿意优先|绿量|绿化|植被|绿荫|平坦优先|少爬坡|少走坡|赏樱|赏花", query):
        preference_query = query
    allow_preferences = route_preference_requested(preference_query, context, history)
    if active_task_request and re.search(r"最短|赶时间|赶课|快一点|快点|尽快|直接到|不绕路|别绕路", query):
        allow_preferences = False
    previous = (context or {}).get("previous_intent") or {}
    prev_constraints = previous.get("constraints") or (context or {}).get("constraints") or {}
    constraint_query = (active_task_request or "") + " " + query
    avoid_slope = prev_constraints.get("slope") == "avoid" or "避坡" in constraint_query or "陡坡" in constraint_query
    if re.search(r"(?:不(?:用|需要)(?:再)?避(?:开)?(?:陡坡|坡)|可以(?:爬|走)(?:坡|陡坡))", query):
        avoid_slope = False
    avoid_steps = bool(re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", constraint_query))
    if re.search(r"(?:可以|允许)(?:走|经过)?(?:楼梯|台阶)|不(?:用|需要)避开(?:楼梯|台阶)", query):
        avoid_steps = False
    active_weights = previous.get("weights") if allow_preferences else None

    def _with_provenance(response):
        """把 run 级 PROV 记录挂到响应内部字段（下游持久化后剥离，不外露）。"""
        return tool_runtime.finish_response(
            response,
            verification_getter=_response_verification,
            on_finished=lambda finished: _record_experience_sample(query, finished),
        )

    loop_result = planner_execution.execute_loop(
        planner_execution.PlannerLoopRequest(
            query=query,
            context=context,
            history=history,
            coord_start=coord_start,
            coord_end=coord_end,
            coord_waypoints=coord_waypoints,
            travel_mode=travel_mode,
            uid=uid,
            active_task_request=active_task_request,
            constraint_query=constraint_query,
            allow_preferences=allow_preferences,
            active_weights=active_weights,
            avoid_slope=avoid_slope,
            avoid_steps=avoid_steps,
            tool_runtime=tool_runtime,
            tool_trace_callback=tool_trace_callback,
            provenance_recorder=_provenance,
            client=client,
            messages=messages,
            started_monotonic=started,
        ),
        planner_execution.PlannerLoopHooks(
            model=config.LLM_MODEL,
            tool_schemas=agent_tools.TOOL_SCHEMAS,
            route_tools={"plan_route", "plan_via_route", "plan_tour", "plan_multimodal_route"},
            max_turns=MAX_TURNS,
            time_budget_s=TIME_BUDGET_S,
            max_reflection_attempts=MAX_REFLECTION_ATTEMPTS,
            reflection_min_budget_s=_REFLECTION_MIN_BUDGET_S,
            llm_max_tokens=LLM_MAX_TOKENS,
            manual_map_start_ref=_manual_map_start_ref,
            explicit_start_name=_explicit_start_name,
            asks_for_origin=_asks_for_origin,
            serialize_result=agent_tools.result_to_json,
            diagnose_route_failure=reflection.diagnose,
            build_reflection_message=reflection.build_reflection_message,
            route_verification_failure_response=_route_verification_failure_response,
            planner_error=PlannerError,
            logger=logger,
            monotonic=time.monotonic,
            perf_counter=time.perf_counter,
        ),
    )
    if loop_result.direct_response is not None:
        return loop_result.direct_response

    return planner_response.finalize_response(
        planner_response.PlannerResponseState(
            query=query,
            context=context,
            coord_start=coord_start,
            coord_end=coord_end,
            travel_mode=travel_mode,
            uid=uid,
            active_task_request=active_task_request,
            agent_elapsed_ms=loop_result.agent_elapsed_ms,
            observations=loop_result.observations,
            turns=loop_result.turns,
            verification_diagnosis=loop_result.verification_diagnosis,
            verification_failure=loop_result.verification_failure,
            verification_retry_exhausted=loop_result.verification_retry_exhausted,
            execute_tool=execute_tool,
            weather_in_structured_answer=loop_result.weather_in_structured_answer,
            final_message=loop_result.final_message,
        ),
        planner_response.PlannerResponseHooks(
            with_provenance=_with_provenance,
            build_route_message=_build_route_message,
            sanitize_message=_sanitize_message,
            verified_continuation_start=_verified_continuation_start,
            recheck_route_candidate_stage=_recheck_route_candidate_stage,
            planner_error=PlannerError,
        ),
    )
