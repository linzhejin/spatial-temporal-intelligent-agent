"""珞珈智行 — Agent 工具箱（LLM function calling 的工具定义与执行器）。

设计原则（v2 全 Agent 架构）：
- LLM 只做决策，不做计算：坐标转换、路网吸附、Dijkstra、顺路比、游览排序全部在此
- 所有工具返回 dict（可 JSON 序列化），失败返回 {"error": ..., "message": ...}
  由 planner 回注给 LLM 自我修正，不抛异常中断循环
- 涉及校内地点的信息一律来自这里（resolve_poi / search_poi_candidates），
  配合系统提示约束 LLM 不编造校内设施
"""

import hashlib
import json
import logging
import math
from copy import deepcopy
import networkx as nx
import os
import re
import threading
import time

from agents import route_state as route_state_module
from agents import route_reuse as route_reuse_module
from agents import counterfactual_planner
from spatial.poi import (
    find_poi_ambiguous, search_by_category, search_pois,
    load_pois, importance_score, _flatten_poi, source_refs_for_poi,
    filter_reported_absent_provider_results, has_source_backed_record,
)
from spatial.poi_taxonomy import (
    ACTIVITY_LABELS, ACTIVITY_SUBCATEGORIES, activities_for_poi,
    matches_activities, resolve_activity_query,
    resolve_activity_sequence,  # noqa: F401 - planner imports this module-level helper.
)
from spatial.network import get_network, load_or_download_network, get_nearest_node, get_node_coords
from spatial.routing import (
    BudgetSearchIncomplete, RouteNoPathError,
    compute_route, compute_via_route, compute_tour_route,
    compute_budgeted_ordered_route, compute_budgeted_multimodal_route,
    rank_via_candidates,
    estimate_duration_min, MODE_SPEEDS_KMH, build_turn_by_turn,
    path_environment_summary,
)
from spatial.routing_index import get_routing_index
from spatial.coord_transform import gcj02_to_wgs84, wgs84_to_gcj02
from spatial import amap_poi
from spatial import temporal_routing
from spatial.amap_poi import navigation_wgs
from spatial.road_conditions import (
    list_conditions, CONDITION_LABELS, apply_conditions_to_graph,
    route_condition_notices, active_condition_overview,
    RoadConditionsUnavailableError,
)
from spatial.route_constraints import positive_budget
from spatial.result_verifier import (
    verify_display_geometry, verify_ordered_route_result, verify_route_result,
    verify_segmented_route_result,
)
from spatial import weather as weather_mod
from agents.routing_policy import select_route_strategy
from agents.preferences import detect_strategy_hint
from agents.route_state import (
    build_route_state,
    current_data_version,
    current_road_condition_version,
)
from agents.timings import add_timings, normalize_timings

logger = logging.getLogger(__name__)

# 沿途 POI 标注阈值（与 routes.py 保持一致的体验）
_ALONG_ROUTE_THRESHOLD_M = 100.0
_ALONG_ROUTE_LIMIT = 8
_ALONG_ROUTE_MIN_IMPORTANCE = 8.0

# 游览默认选点数量与总长上限
_TOUR_DEFAULT_MAX_POIS = 6
_TOUR_MAX_TOTAL_M = 6000.0
_MAX_VIA_POINTS = 10
_MAX_CLARIFY_OPTIONS = 5
_MAX_ENDPOINT_ACCESS_SNAP_M = 80.0
_REACHABILITY_MAX_ACCESS_SNAP_M = _MAX_ENDPOINT_ACCESS_SNAP_M
_COMPARISON_STRATEGIES = (
    ("shortest", "最短路径"),
    ("scenery", "风景优先"),
    ("flat", "平坦优先"),
    ("greenery", "绿意优先"),
)


def is_open_ended_activity_stop(name: str) -> bool:
    """Distinguish an activity search from a concrete named route stop."""
    text = str(name or "").strip()
    if not resolve_activity_query(text):
        return False
    return bool(re.search(
        r"^(?:(?:去|想|想要)?(?:找|推荐|打|踢|吃|喝|跑步|运动|健身|自习)|"
        r"附近|最近|任意|随便|一个|一家)|能.+的地方|附近", text,
    ))


def ordered_via_request(query: str) -> dict | None:
    """Recognize a bounded ordered trip, without assuming a timed visit or loop."""
    text = (query or "").strip().rstrip("。.!！")
    # These requests need itinerary/model handling; do not drop a real budget,
    # dwell, return leg, or a second task while recognizing place names.
    if re.search(
        r"行程|游览|停留|休息|逛|返回|回到|回起点|回原地|回程|环线|分钟|小时|一刻钟|"
        r"\d+\s*(?:分|秒)|天气|无障碍|轮椅|距离|公里|千米|不超过|最多|以内", text,
    ):
        return None
    match = re.fullmatch(
        r"(?:请|请帮我|帮我|带我)?\s*(?:从|由)(?P<start>[^，,。；;]+?)"
        r"(?:出发)?\s*[，,]?\s*(?P<order>先(?:经过|途经|去|到)|依次(?:去|到|经过|途经))(?P<sequence>.+)", text,
    )
    if not match:
        return None
    parts = re.split(
        r"[，,；;]\s*(?=步行|走路|骑行|骑车|开车|驾车|避开|不走|不要走|绕开|避坡|平坦优先|风景优先|绿意优先|最短)",
        match.group("sequence"), maxsplit=1,
    )
    # Only consume suffixes whose meaning this existing route path preserves.
    # Unknown requirements must reach the model, never become another place
    # or disappear after a recognized mode/constraint prefix.
    if len(parts) > 1 and not re.fullmatch(
        r"(?:(?:步行|走路|骑行|骑车|开车|驾车|避坡|避开陡坡|"
        r"(?:避开|不走|不要走|绕开)(?:台阶|楼梯)|平坦优先|风景优先|绿意优先|最短(?:路径)?)"
        r"\s*(?:(?:[，,；;]|并且|并|且)\s*)?)+", parts[1],
    ):
        return None
    sequence = parts[0]
    list_separator = "、|" if match.group("order").startswith("依次") or match.group("order") in ("先经过", "先途经") else ""
    separator = (r"\s*(?:" + list_separator
                 + r"[，,；;]\s*(?:再|然后|接着|最后)(?:去|到|前往|经过|途经)?"
                 + r"|(?:再|然后|接着|最后)(?:去|到|前往|经过|途经))\s*")
    points = re.split(separator, sequence)
    points = [point.strip() for point in points]
    if (not 2 <= len(points) <= _MAX_VIA_POINTS + 1
            or any(not point or len(point) > 40 or re.search(r"[，,。；;？?]|帮我|导航|路线", point)
                   for point in points)):
        return None
    if any(is_open_ended_activity_stop(point) for point in points):
        return None
    return {"start": match.group("start").strip(), "via": points[:-1], "end": points[-1]}


def _data_version_for_graph(graph) -> str:
    """Expose a real graph version when available; keep metadata failure non-fatal."""
    try:
        return current_data_version(graph)
    except (AttributeError, TypeError, ValueError):
        logger.warning("无法从当前工具上下文计算路网版本标识")
        return "unavailable"


# ===========================================================================
# 工具入参 Schema（OpenAI function calling 格式，DeepSeek 兼容）
# ===========================================================================

_ENDPOINT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "地点名称（POI 名/别名）；coord 类型时为显示名"},
        "poi_id": {"type": "string", "description": "已检索候选地点的稳定 ID；优先于名称重新匹配"},
        "type": {"type": "string", "enum": ["poi", "coord"],
                 "description": "poi=校内地点名；coord=WGS-84 坐标（如用户 GPS 定位）"},
        "lng": {"type": "number", "description": "经度（仅 type=coord 时填，WGS-84）"},
        "lat": {"type": "number", "description": "纬度（仅 type=coord 时填，WGS-84）"},
    },
    "required": ["name"],
}

_PREFERENCE_SCHEMA = {
    "constraints": {
            "type": "object",
            "description": "用户明确提出的通行、距离或时间硬约束；没有证据时不能声称已满足",
            "properties": {
                "distance": {"type": "string", "enum": ["short", "medium", "long"]},
                "slope": {"type": "string", "enum": ["avoid", "normal", "prefer"]},
                "avoid_steps": {"type": "boolean", "description": "用户明确要求不走台阶时设为 true；仅过滤已标注台阶的路段，未知通行属性不能视为已核实"},
                "scenery": {"type": "string", "enum": ["high", "normal"]},
                "max_distance_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "整条路网边序列的最大长度（米）；不含未核实的末端直线接驳，接驳距离另行提示"},
                "max_duration_s": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "整条路网边序列的最大估算通行时间（秒）；不含未核实的末端直线接驳；plan_itinerary 另计各站停留时间"},
                "excluded_edge_ids": {"type": "array", "items": {"type": "string"},
                                      "description": "已知路段的精确有向 (u,v,key) JSON 三元组；不能凭道路名称猜 ID"},
                "require_verified_accessibility": {"type": "boolean",
                    "description": "要求已核实的全程无障碍证据；缺证据时必须说明无法保证"},
            },
    },
    "weights": {
        "type": "object",
        "description": "仅当用户明确给出数值比例时填写。普通通勤不填，由策略层执行纯最短路径 1.00/0.00/0.00",
        "properties": {
            "distance": {"type": "number"},
            "slope": {"type": "number"},
            "scenery": {"type": "number"},
            "greenery": {"type": "number"},
        },
    },
    "mode": {"type": "string", "enum": ["walk", "bike", "drive"],
             "description": "出行方式，默认 walk；用户明确说骑车/开车时才改"},
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "resolve_poi",
            "description": "按名称解析校内地点。用户提到的地点名不明确或你想确认它是否存在时调用。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "地点名称或别名"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_place_details",
            "description": "返回校园主数据中地点的名称、别名、类别、位置、来源与核实状态。开放时间、入口和无障碍信息没有登记时明确返回 unknown；查不到只表示当前主数据未匹配，不代表现实中不存在。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "地点正式名称或别名"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_poi_candidates",
            "description": "按类别/关键词检索校内地点候选。推荐附近地点时必须传用户本轮起点；工具会先检索完整类别，再按当前可用路网距离排序，估算距离包含起点和地点到路网节点的直线接驳，两端都未经现场核实。没有起点时应先询问；列举目录时可以不传起点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {**_ENDPOINT_SCHEMA, "description": "附近推荐的本轮起点，可为坐标或校内地点；不可用旧路线终点代替"},
                    "subcategory": {
                        "type": "string",
                        "description": "细分类别：canteen 食堂 / restaurant 餐厅 / fastfood 快餐小吃 / "
                                       "coffee 咖啡 / tea_drink 奶茶饮品 / supermarket 超市 / "
                                       "convenience_store 便利店 / market 集贸市场 / toilet 卫生间 / "
                                       "library 图书馆 / classroom 教学楼 / gym 体育馆 / field 运动场 / "
                                       "pool 游泳池 / sakura 赏樱 / lake 湖泊 / hill 山景 / park 公园广场 / "
                                       "landmark 地标 / bank 银行 / hospital 医院 / post 邮政 等",
                    },
                    "subcategories": {
                        "type": "array", "items": {"type": "string"},
                        "description": "一个模糊需求覆盖的多个细分类；例如‘美食’传 canteen、restaurant、fastfood",
                    },
                    "activities": {
                        "type": "array", "items": {"type": "string", "enum": sorted(ACTIVITY_LABELS)},
                        "description": "按地点支持的用途精确筛选；例如 basketball、badminton、running、meal",
                    },
                    "poi_type": {"type": "string", "enum": ["dining", "study", "sports", "dorm", "gate",
                                                            "scenery", "service", "area"]},
                    "keyword": {"type": "string", "description": "名称关键词模糊匹配"},
                    "season": {"type": "string", "enum": ["spring", "summer", "autumn", "winter"]},
                    "near_poi": {"type": "string", "description": "兼容旧调用的起点 POI 名；推荐优先传 start"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                    "include_minor": {"type": "boolean",
                                      "description": "是否包含小店铺（连锁奶茶/咖啡档口），默认 true"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                               "description": "附近推荐默认 4 个，目录检索默认 10 个"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_reachable_places",
            "description": "按已标记可通行路网搜索附近地点候选；地点到路网的最后一段是直线接驳估算、未经通行核实。用户问‘步行十分钟内有什么食堂/附近能去哪’时调用，不能把候选宣称为入口已确认可达。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "subcategory": {"type": "string", "description": "地点细分类，如 canteen、coffee、gym、library"},
                    "subcategories": {"type": "array", "items": {"type": "string"},
                                      "description": "可同时查询多个地点细分类"},
                    "activities": {
                        "type": "array", "items": {"type": "string", "enum": sorted(ACTIVITY_LABELS)},
                        "description": "按地点支持的用途精确筛选，如 basketball、running、meal",
                    },
                    "poi_type": {"type": "string", "enum": ["dining", "study", "sports", "dorm", "gate", "scenery", "service", "area"]},
                    "keyword": {"type": "string", "description": "地点名称关键词"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "max_distance_m": {"type": "number", "description": "最大路网距离（米）；与 max_time_min 二选一"},
                    "max_time_min": {"type": "number", "description": "最大估算路网时间（分钟）；与 max_distance_m 二选一，默认 10 分钟"},
                    "include_minor": {"type": "boolean", "default": True},
                    "constraints": {"type": "object", "properties": {
                        "slope": {"type": "string", "enum": ["avoid", "normal"]},
                        "avoid_steps": {"type": "boolean", "description": "用户明确要求不走台阶时设为 true；只过滤已标记台阶的边"},
                    }},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                },
                "required": ["start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_routes",
            "description": "在相同起终点、出行方式、硬约束和路况快照下，对比最短、风景优先、绿意优先、平坦优先四种路线。绿意依据路侧 Sentinel-2 NDVI 分级，与人工景观评分分开。仅在用户明确要求比较路线或选择策略时调用；返回可核对的距离、估算时间、坡度、景观和绿量指标，不替用户切换当前路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_route",
            "description": "规划起点到终点的单段路线。已核实的定时道路事件按计划经过每条路段的估算时刻核验；道路传闻可先用 scene_query_keyword 查线索，未核实信息不会直接封路。用户意图存在歧义时，可用 decision_scenarios 做反事实规划。若用户明确要求保留备选、边走边查，且已给出道路开放/封闭/未知三种情景与绝对到达截止时刻，可附 execution_policy 合成共享路段、查证分支和超时保底；查询返回待核实线索时，可把本次查询中的 clue_id 填入 scene_clue_ids，由服务端核对来源、冲突和道路绑定后生成条件分支。无法唯一定位或来源冲突时不生成路线。未核实的开放情景只是待观察条件，不是当前事实。明确的用户约束不得放宽。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    **_PREFERENCE_SCHEMA,
                    "departure_time": {
                        "type": "string",
                        "description": "可选当前或未来的计划出发时刻，必须是带时区的 ISO 8601 时间（如 2026-12-05T08:30:00+08:00）；用于逐路段匹配已核实的定时管制，不支持回溯规划。",
                    },
                    "scene_query_keyword": {
                        "type": "string", "minLength": 1, "maxLength": 120,
                        "description": "可选道路现场疑问的道路名或地点关键词。填写后服务端先查登记线索；无记录时提示 Agent 对近期问题查一次公开来源。pending/reviewing 只作未核实信息，不改变路线通行状态。",
                    },
                    "decision_question": {
                        "type": "string", "maxLength": 240,
                        "description": "仅在用户表述存在会影响路线选择的真实歧义时填写；写出区分不同理解的简短问题。",
                    },
                    "decision_scenarios": {
                        "type": "array", "minItems": 2, "maxItems": 4,
                        "description": "对同一条单段路线的 2 至 4 种合理解释做反事实规划。起终点只能补充同名候选地点 ID 来消解歧义，不能替换用户地点；已明确的用户约束不得放宽。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "minLength": 1, "maxLength": 80,
                                          "description": "面向用户的简洁中文选项，例如‘最短路线’或‘较平坦路线’。"},
                                "observation_outcome": {
                                    "type": "string",
                                    "enum": ["verified_open", "verified_closed", "unknown"],
                                    "description": "仅用于 execution_policy：表示未来查证结果；unknown 包含超时、过期、不匹配或未核实，不代表道路畅通。",
                                },
                                "overrides": {
                                    "type": "object",
                                    "properties": {
                                        "start": _ENDPOINT_SCHEMA,
                                        "end": _ENDPOINT_SCHEMA,
                                        "mode": {"type": "string", "enum": ["walk", "bike", "drive"]},
                                        "strategy": {"type": "string", "enum": ["shortest", "recommended", "scenery", "flat", "greenery"]},
                                        "constraints": _PREFERENCE_SCHEMA["constraints"],
                                        "departure_time": {
                                            "type": "string",
                                            "description": "用于反事实路线核验的候选出发时刻，必须包含时区。",
                                        },
                                    },
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["label", "overrides"],
                            "additionalProperties": False,
                        },
                    },
                    "execution_policy": {
                        "type": "object",
                        "description": "可选的单分叉条件执行策略设置；必须与 decision_scenarios 一起给出。",
                        "properties": {
                            "fallback_label": {
                                "type": "string", "minLength": 1, "maxLength": 80,
                                "description": "observation_outcome=unknown 的情景名称；该路线必须避开所有待查封闭边。",
                            },
                            "arrival_deadline": {
                                "type": "string",
                                "description": "用户确认的最晚到达时间，须为带时区的 ISO 8601 时间。",
                            },
                            "scene_clue_ids": {
                                "type": "array", "minItems": 1, "maxItems": 5,
                                "items": {"type": "string", "minLength": 1, "maxLength": 64},
                                "description": "可选的本次 query_road_clues 返回的待核实线索编号。仅在路线需要边走边查时使用，服务端仅在多来源字段一致且绑定到唯一同一道路后生成假设分支。",
                            },
                        },
                        "required": ["fallback_label", "arrival_deadline"],
                        "additionalProperties": False,
                    },
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_via_route",
            "description": "规划带途经点的路径：如'去上课路上顺便买个笔记本'。via 可以指名具体地点，"
                         "也可以只给类别（自动从该类别里挑最顺路的），也可以用坐标设途经点。"
                         "先到某处、再到某处、最后到终点属于本工具，使用有序 via_points；不得臆造时间预算、停留或返程。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    "via_name": {"type": "string", "description": "途经地点名（与 via_subcategory/via_coord 三选一）"},
                    "via_subcategory": {"type": "string",
                                        "description": "途经类别（如 supermarket/coffee/canteen），"
                                                       "自动选顺路的，与 via_name 二选一"},
                    "via_activity": {"type": "string", "enum": sorted(ACTIVITY_LABELS),
                                     "description": "按用途选一个顺路地点，例如 basketball、coffee、meal"},
                    "via_coord": {"type": "object",
                                  "description": "途经点坐标（WGS-84），与 via_name/via_subcategory 三选一",
                                  "properties": {
                                      "lng": {"type": "number", "description": "经度 WGS-84"},
                                      "lat": {"type": "number", "description": "纬度 WGS-84"},
                                  },
                                  "required": ["lng", "lat"]},
                    "via_points": {
                        "type": "array",
                        "description": "按用户给出的先后顺序必须经过的多个途经点；每项为地点名或 WGS-84 坐标。最多 10 个。与 via_name/via_subcategory/via_coord 单点参数互斥。",
                        "minItems": 1,
                        "maxItems": _MAX_VIA_POINTS,
                        "items": _ENDPOINT_SCHEMA,
                    },
                    **_PREFERENCE_SCHEMA,
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_itinerary",
            "description": "仅在用户明确给出时间预算的行程中使用，不得自行编造预算。单纯先到、再到、最后到的多点路线用 plan_via_route。计算路网步行时间估算与每站停留时间；超预算时只返回差额和可行性，不把路线作为已满足要求的结果提交。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "stops": {"type": "array", "minItems": 1, "maxItems": _MAX_VIA_POINTS,
                              "items": _ENDPOINT_SCHEMA,
                              "description": "按用户指定顺序访问的地点"},
                    "end": {**_ENDPOINT_SCHEMA, "description": "结束地点；不填时默认回到起点"},
                    "time_budget_min": {"type": "number", "exclusiveMinimum": 0,
                                        "maximum": 1440, "description": "可用总时间，分钟"},
                    "stop_duration_min": {"type": "number", "minimum": 0, "maximum": 240,
                                          "default": 15, "description": "每个地点的停留估算分钟数，默认 15"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                    "weights": _PREFERENCE_SCHEMA["weights"],
                },
                "required": ["start", "stops", "time_budget_min"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_tour",
            "description": "规划多点游览路线：如'游客想逛遍全校''推荐一条赏樱路线'。"
                         "未指定地点时自动选点；用户点名地点时将其作为必经站，生成环线或开放路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string",
                              "description": "游览主题：sakura 赏樱 / scenery 全校风景（默认）/ "
                                             "lake 湖畔 / landmark 地标建筑"},
                    "season": {"type": "string", "enum": ["spring", "summer", "autumn", "winter"],
                               "description": "按季节标签筛点，如春天赏樱"},
                    "start": _ENDPOINT_SCHEMA,
                    "loop": {"type": "boolean", "description": "true=回到起点环线（默认），false=开放路线"},
                    "max_pois": {"type": "integer", "description": "游览点数量上限 2~8，默认 6"},
                    "poi_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 8,
                        "description": "用户明确指定的必经游览地点，全部纳入路线；不得用其他景点替代。",
                    },
                    **_PREFERENCE_SCHEMA,
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_multimodal_route",
            "description": "规划分段换乘路径：如'先骑车到樱花大道再步行到珞珈山'"
                         "'骑车到校门再走进去'这类一次出行含多种出行方式的需求。"
                         "每段单独给 mode 和终点；第 N 段终点自动作为第 N+1 段起点。"
                         "不用于普通单方式路径（用 plan_route 即可）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "legs": {
                        "type": "array",
                        "description": "换乘段列表（2~4 段）。每段独立规划，按顺序拼接",
                        "items": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string",
                                         "enum": ["walk", "bike", "drive"],
                                         "description": "本段出行方式"},
                                "end": _ENDPOINT_SCHEMA,
                                "via_name": {"type": "string",
                                             "description": "本段途经点（可选）；"
                                                            "不填则直接走终点"},
                            },
                            "required": ["mode", "end"],
                        },
                        "minItems": 2,
                        "maxItems": 4,
                    },
                    **{k: v for k, v in _PREFERENCE_SCHEMA.items()
                       if k != "mode"},
                },
                "required": ["start", "legs"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询武汉当前实时天气。用户问天气/要不要带伞/适不适合出门时必须调用，不允许凭印象回答。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_live_traffic",
            "description": "查询武汉大学校园及周边的高德实时机动车路况。用户询问当前拥堵/交通状态时必须调用；只返回供应商实际覆盖的路段，未返回不表示畅通。该数据不等于封路/施工确认，不用于步行或骑行路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "road_name": {
                        "type": "string",
                        "description": "可选道路名，按规范化后的精确道路名筛选，不做模糊猜测",
                    },
                    "limit": {
                        "type": "integer", "minimum": 1, "maximum": 30, "default": 20,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_road_conditions",
            "description": "查询当前生效的封路/施工/积水/事故/活动管制等路况事件（绑定具体路段，步行也会绕封路）。用户问'哪里在修路''哪段封了''能不能走'时必须调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_road_clues",
            "description": "查询路况线索：默认返回已采纳事件和待复核线索，待复核记录保留各自原始状态。"
                           "已采纳记录可结合来源描述为已确认；pending/reviewing 只能表述为“有线索显示……尚未核实”。"
                           "返回线索 ID、来源标签、可信度、摘要、有效期、绑定路段名和事件 ID，不返回原文全文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["adopted", "pending", "reviewing", "rejected", "expired"],
                        "description": "可选状态筛选；不填时覆盖已采纳和待复核（pending/reviewing）线索",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["official_notice", "web", "vision", "ugc_report"],
                        "description": "可选来源筛选",
                    },
                    "keyword": {"type": "string", "description": "按摘要、地点或道路名筛选"},
                    "near": {
                        "type": "object",
                        "description": "按已绑定候选路段做空间筛选，必须明确坐标系；未绑定路段的线索不会作为附近结果返回",
                        "properties": {
                            "lng": {"type": "number"},
                            "lat": {"type": "number"},
                            "crs": {"type": "string", "enum": ["GCJ02"]},
                            "radius_m": {"type": "number", "minimum": 1, "maximum": 5000, "default": 300},
                        },
                        "required": ["lng", "lat", "crs"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "collect_road_clues",
            "description": "通过服务端已注册的采集器登记道路线索：source=web 时检索网页（C 级），"
                           "source=official_notice 时把用户给出的通知原文登记为 A 级待核对线索。"
                           "结果是待处理线索，最多登记 3 条；同一地点 10 分钟内限流，单次调用硬上限 8 秒。"
                           "失败或超时统一返回 unavailable，不得编造道路或事件。"
                           "采集成功也只表示已登记待核实，不代表已确认或已影响路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string", "enum": ["web", "official_notice"],
                        "description": "采集来源；默认 web。网页检索用 query/url，官方通知用 notice_text",
                    },
                    "query": {"type": "string", "description": "道路、地点或事件关键词（web）"},
                    "place": {"type": "string", "description": "用户关心的地点或区域，用于限流和检索"},
                    "url": {"type": "string", "description": "用户直接给出的公开网页链接"},
                    "notice_text": {
                        "type": "string",
                        "description": "官方通知原文（official_notice 必填，至少 10 字）；不得由你补写原文没有的内容",
                    },
                    "summary": {
                        "type": "string",
                        "description": "可选摘要，只能概括原文已明确说到的道路、时间与影响",
                    },
                    "draft": {
                        "type": "object",
                        "description": "可选结构化草稿；没有原文依据的字段必须留空，不得推测",
                        "properties": {
                            "event_type": {"type": "string"},
                            "name": {"type": "string"},
                            "place": {"type": "string"},
                            "road_hint": {"type": "string"},
                            "direction": {"type": "string"},
                            "action": {"type": "string"},
                            "affected_modes": {"type": "array", "items": {"type": "string"}},
                            "valid_from": {"type": "string"},
                            "valid_to": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_field_clue",
            "description": "登记用户描述的现场路况线索（地点、坐标、描述、照片引用），只返回“已登记，待核实”和线索 ID。"
                           "本工具没有采纳或发布权限，不能创建道路事件，也不能影响路线。"
                           "坐标必须明确说明 GCJ02 或 WGS84；未提供坐标或图片时保留已有信息，不要自动补造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "现场地点或道路名"},
                    "coord": {
                        "type": "object",
                        "properties": {
                            "lng": {"type": "number"},
                            "lat": {"type": "number"},
                            "crs": {"type": "string", "enum": ["GCJ02", "WGS84"]},
                        },
                        "required": ["lng", "lat", "crs"],
                    },
                    "description": {"type": "string", "description": "用户描述的现场情况"},
                    "media_id": {"type": "string", "description": "用户提供的照片或媒体引用"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "信息不足或存在歧义时向用户提问澄清（如起点缺失、地点有多个候选）。调用后本轮对话结束。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "给用户的问题，口语化、简短"},
                    "options": {"type": "array", "items": {"type": "string"},
                                "maxItems": _MAX_CLARIFY_OPTIONS,
                                "description": "可选回答，最多 5 个"},
                    "slot": {"type": "string",
                             "enum": ["start", "destination", "activity", "sport",
                                      "selection", "follow_up", "other"],
                             "description": "本次只追问的一项信息类型；能确定时填写，不能确定可省略"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_followup",
            "description": "向用户推荐 2~3 个后续可能的问法。在给出最终答复前调用，让用户能一键继续。",
            "parameters": {
                "type": "object",
                "properties": {
                    "suggestions": {
                        "type": "array",
                        "items": {"type": "object",
                                  "properties": {
                                      "label": {"type": "string", "description": "按钮显示文字（≤10 字）"},
                                      "query": {"type": "string", "description": "点击后发送的自然语言 query"},
                                  },
                                  "required": ["label", "query"]},
                        "description": "2~3 个跟进建议",
                    },
                },
                "required": ["suggestions"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}

# 终止型工具：调用即结束本轮循环
TERMINAL_TOOLS = {"ask_user"}


# ===========================================================================
# 内部辅助（确定性计算）
# ===========================================================================

def _ensure_graph():
    G = get_network()
    if G is not None:
        return G
    return load_or_download_network()


def _parse_linestring(wkt):
    if not wkt or not isinstance(wkt, str):
        return None
    m = re.match(r"LINESTRING\s*\((.*)\)", wkt.strip(), re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    pts = []
    for pair in m.group(1).split(","):
        parts = pair.strip().split()
        if len(parts) >= 2:
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return pts if pts else None


def _path_to_coords(G, route_nodes, route_edges=None):
    """路径节点序列 → 密集坐标序列（WGS-84，含边 geometry 中间点）。"""
    if not route_nodes:
        return []
    coords = []
    for i in range(len(route_nodes) - 1):
        u, v = route_nodes[i], route_nodes[i + 1]
        edge_data = G.get_edge_data(u, v)
        if not edge_data:
            continue
        data = (edge_data[route_edges[i][2]] if route_edges is not None
                else min(edge_data.values(), key=lambda d: d.get("length", float("inf"))))
        if not coords:
            ulng, ulat = get_node_coords(G, u)
            coords.append({"lng": round(ulng, 6), "lat": round(ulat, 6)})
        pts = _parse_linestring(data.get("geometry")) if data.get("geometry") else None
        if pts and len(pts) >= 2:
            ulng, ulat = get_node_coords(G, u)
            if (pts[0][0] - ulng) ** 2 + (pts[0][1] - ulat) ** 2 > (pts[-1][0] - ulng) ** 2 + (pts[-1][1] - ulat) ** 2:
                pts.reverse()
            for lng, lat in pts[1:]:
                coords.append({"lng": round(lng, 6), "lat": round(lat, 6)})
        else:
            vlng, vlat = get_node_coords(G, v)
            coords.append({"lng": round(vlng, 6), "lat": round(vlat, 6)})
    return coords


def _coords_wgs_to_gcj(coords_list):
    if not coords_list:
        return coords_list
    return [{"lng": round(gcj_lng, 6), "lat": round(gcj_lat, 6)}
            for c in coords_list
            for gcj_lng, gcj_lat in [wgs84_to_gcj02(c["lng"], c["lat"])]]


def _build_steps_gcj(G, route_nodes, mode, end_name="", route_edges=None):
    """逐步转向指令（动作点转 GCJ-02）。失败返回 []，不阻断路径规划。"""
    if not route_nodes or len(route_nodes) < 2:
        return []
    try:
        steps = build_turn_by_turn(
            G, route_nodes, mode=mode, end_name=end_name or "", route_edges=route_edges,
        )
    except Exception:
        logger.warning("转向指令生成失败 mode=%s", mode, exc_info=True)
        return []
    for s in steps:
        p = s.get("point")
        if p:
            g_lng, g_lat = wgs84_to_gcj02(p["lng"], p["lat"])
            s["point"] = {"lng": round(g_lng, 6), "lat": round(g_lat, 6)}
    return steps


def _merge_leg_steps(legs):
    """合并多段（途经/环线）指令：中间到达点转为"途经点"提示，去掉后续段的出发指令，
    累计距离整体平移并重排 seq。"""
    merged = []
    cum_offset = 0.0
    valid = [leg.get("steps") or [] for leg in legs]
    valid = [(i, st) for i, st in enumerate(valid) if st]
    for idx, (leg_i, steps) in enumerate(valid):
        is_last = idx == len(valid) - 1
        for s in steps:
            t = s.get("type")
            if idx > 0 and t == "depart":
                continue
            ns = dict(s)
            if t == "arrive" and not is_last:
                ns["type"] = "via"
                ns["action"] = "via"
                via_name = legs[leg_i].get("end_name") or "途经点"
                ns["text"] = f"到达途经点（{via_name}），继续前行"
            ns["cumulative_m"] = round(cum_offset + float(s.get("cumulative_m", 0) or 0), 1)
            merged.append(ns)
        # 下一段的累计距离偏移 = 本段最后一条累计值（本段总长）
        cum_offset += float(steps[-1].get("cumulative_m", 0) or 0)
    for i, s in enumerate(merged):
        s["seq"] = i
    return merged


def _haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _poi_public(poi: dict, with_coords: bool = True, with_provenance: bool = False) -> dict:
    """给 LLM/前端看的精简 POI 结构（坐标保持 GCJ-02，与前端一致）。"""
    subcategory = poi.get("subcategory", "")
    supported_activities = set(activities_for_poi(poi))
    provider_type = (str(poi.get("type_name") or "").strip()[:200]
                     if poi.get("source") == "amap_online" else "")
    provider_activities = set()
    if provider_type and poi.get("type") == "sports":
        evidence = resolve_activity_query(provider_type) or {}
        provider_activities = set(evidence.get("activities") or []) & {
            "basketball", "badminton", "table_tennis", "football", "volleyball", "tennis",
            "running", "fitness", "swimming"}
        supported_activities.update(provider_activities)
    supported_activities = sorted(supported_activities)
    out = {
        "name": poi.get("name", ""),
        "type": poi.get("type", ""),
        "subcategory": subcategory,
        "subcategory_label": _SUBCATEGORY_LABELS.get(subcategory, subcategory),
        "campus": poi.get("campus") or "",
        "activities": supported_activities,
        "activity_labels": [ACTIVITY_LABELS[value] for value in supported_activities],
        "description": (poi.get("description") or "")[:120],
        "scenery_score": poi.get("scenery_score"),
    }
    if provider_type:
        out["type_name"] = provider_type
    if provider_activities:
        out["activity_basis"] = "地图类型记录：" + provider_type
    elif poi.get("activity_basis"):
        out["activity_basis"] = str(poi["activity_basis"])[:300]
    if with_coords:
        out["lat"] = poi.get("lat")
        out["lng"] = poi.get("lon") or poi.get("lng")
    if with_provenance:
        out.update({
            "poi_id": poi.get("id"),
            "source_refs": source_refs_for_poi(poi)[:5],
            "verification_status": (poi.get("verification_status")
                                    if poi.get("verification_status") not in (None, "legacy_unverified")
                                    else "source_only" if source_refs_for_poi(poi)
                                    else "legacy_unverified"),
            "coordinate_verification_status": poi.get("coordinate_verification_status") or "unknown",
            "opening_hours": poi.get("opening_hours") or "unknown",
            "source": poi.get("source") or "campus_catalog",
            "observed_at": poi.get("observed_at"),
            "coordinate_system": poi.get("coordinate_system") or "GCJ-02",
            "provider_distance_m": poi.get("distance_m") if poi.get("source") == "amap_online" else None,
        })
        if poi.get("aliases"):
            out["aliases"] = list(poi.get("aliases") or [])[:8]
    return out


_SUBCATEGORY_LABELS = {
    "canteen": "食堂", "restaurant": "餐厅", "fastfood": "快餐/小吃",
    "coffee": "咖啡", "tea_drink": "茶饮", "supermarket": "超市",
    "convenience_store": "便利店", "market": "集贸市场", "toilet": "卫生间",
    "library": "图书馆", "classroom": "教学楼", "college": "院系楼",
    "laboratory": "实验室", "building": "建筑",
    "study_other": "学习场所", "field": "运动场", "sports_field": "运动场地",
    "gym": "体育馆", "court": "球场", "pool": "游泳场馆",
    "sports_centre": "综合体育设施", "sports_other": "其他运动设施",
    "sakura": "赏樱点", "lake": "湖景", "hill": "山景", "park": "公园",
    "square": "广场", "landmark": "地标", "gate": "校门", "dormitory": "宿舍",
    "hospital": "医院", "bank": "银行", "post": "邮政", "activity_center": "活动中心",
    "area": "区域", "museum": "展馆", "culture": "文化场所", "service": "服务点",
    "pavilion": "亭阁",
}


def infer_recommendation_subcategories(query: str) -> list[str] | None:
    """把模糊地点需求映射到校园主数据已有类别；无法可靠判断时返回 None。"""
    controlled = resolve_activity_query(query)
    if controlled:
        if controlled.get("status") != "resolved":
            return None
        return list(controlled.get("subcategories") or []) or None
    text = re.sub(r"\s+", "", str(query or "")).lower()
    if not text:
        return None

    broad_food = r"美食|吃饭|吃点|吃什么|吃东西|吃的|觅食|饿了|早点|午饭|午餐|晚饭|晚餐|早餐|早饭|夜宵|餐饮"
    if "食堂" in text and not re.search(broad_food, text):
        return ["canteen"]
    if "餐厅" in text and not re.search(broad_food, text):
        return ["restaurant"]
    if "快餐" in text and not re.search(broad_food, text):
        return ["fastfood"]
    if re.search(broad_food + r"|好吃|味道好", text):
        return ["canteen", "restaurant", "fastfood"]
    if any(term in text for term in ("快餐", "小吃", "炸鸡", "汉堡")):
        return ["fastfood"]
    if any(term in text for term in ("餐厅", "饭店", "聚餐")):
        return ["restaurant"]

    asks_coffee = any(term in text for term in ("咖啡", "coffee", "拿铁", "美式"))
    asks_tea = any(term in text for term in ("奶茶", "茶饮", "果茶", "果汁", "柠檬茶", "喝饮料"))
    if asks_coffee and asks_tea:
        return ["coffee", "tea_drink"]
    if asks_coffee:
        return ["coffee"]
    if asks_tea:
        return ["tea_drink"]
    if any(term in text for term in ("喝点东西", "喝点啥", "喝的", "饮品", "饮品店", "饮料", "饮料店", "来杯")):
        return ["coffee", "tea_drink"]

    if any(term in text for term in ("游泳", "游个泳")):
        return ["pool"]
    if any(term in text for term in ("打球", "球场")):
        return ["court"]
    if any(term in text for term in ("跑步", "操场")):
        return ["field", "sports_field"]
    if any(term in text for term in ("运动", "锻炼", "健身")):
        return ["field", "sports_field", "court", "gym", "pool", "sports_centre", "sports_other"]

    if "图书馆" in text:
        return ["library"]
    if any(term in text for term in (
            "自习", "学习的地方", "找地方学习", "学习场所", "想学习",
            "看书", "复习", "备考", "写作业", "安静的地方")):
        return ["library", "study_other"]
    if any(term in text for term in ("卫生间", "厕所", "公共厕所", "洗手间", "公厕")):
        return ["toilet"]
    if any(term in text for term in ("集贸市场", "农贸市场", "菜市场", "菜场")):
        return ["market"]
    if any(term in text for term in ("便利店", "便利商店")):
        return ["convenience_store"]
    if any(term in text for term in (
            "超市", "买东西", "零食", "文具", "购物")):
        return ["supermarket"]
    if any(term in text for term in ("赏樱", "看樱花", "樱花")):
        return ["sakura"]
    if any(term in text for term in ("看湖", "湖边", "东湖边", "看湖景")):
        return ["lake"]
    return None


def is_poi_catalog_query(query: str) -> bool:
    """区分无位置要求的目录问题与需要按当前位置排序的推荐。"""
    text = str(query or "")
    if re.search(r"附近|周边|最近|离我|从.{1,20}(?:找|推荐|去哪)|按距离|推薦|推荐|帮我挑", text):
        return False
    return bool(re.search(r"有哪些|都有哪些|列出|列一下|名单|清单|全部|所有|一共有多少|有多少", text))


def recommendation_near_reference_from_text(query: str) -> str | None:
    """Identify the named center of a nearby search, independent of trip origin."""
    text = str(query or "").strip()
    match = re.search(r"(?:在|去|到|前往)\s*([^，,。；;！？?]{1,40}?)(?:附近|周边|旁边|一带)", text)
    return match.group(1).strip() if match and match.group(1).strip() else None


def recommendation_explicit_origin_from_text(query: str) -> str | None:
    """提取明确的出发地，不把“去某处附近”视为出发地。"""
    text = str(query or "").strip()
    patterns = (
        r"我(?:现在)?在\s*([^，,。；;]+)",
        r"(?:从|由)\s*([^，,。；;]+)",
        r"起点(?:设为|是|为|在|[:：])\s*([^，,。；;]+)",
    )
    stop_words = r"(?:(?:步行|骑行|驾车|开车)出发|附近|周边|旁边|周围|一带|这边|出发|开始|先|想|准备|打算|帮我|请|推荐|找|吃|喝|运动|锻炼|学习|逛|游玩|去|到).*$"
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        name = re.sub(stop_words, "", match.group(1)).strip()
        if name and name not in {"我这", "我这里", "我的位置", "当前位置", "这里", "这儿"} \
                and not is_deictic_origin(name):
            return name
    return None


def recommendation_origin_from_text(query: str) -> str | None:
    """兼容旧调用：优先明确出发地，否则使用明确的附近参照点。"""
    return (recommendation_explicit_origin_from_text(query)
            or recommendation_near_reference_from_text(query))


def is_deictic_origin(name: str) -> bool:
    """A reference to a saved origin is not a new POI name."""
    compact = re.sub(r"\s+", "", str(name or ""))
    return bool(re.fullmatch(
        r"(?:(?:刚才|之前|先前|原来|上次|前面)(?:的)?|原)"
        r"(?:起点|出发点|出发地|位置|地点)", compact,
    ))


def _query_has_explicit_poi_destination(query: str) -> bool:
    text = re.sub(r"\s+", "", str(query or ""))
    if not text:
        return False
    target = re.search(r"(?:导航到|带我(?:去|到)|前往|去|到|找|定位到)(.+)$", text)
    if not target:
        return False
    tail = target.group(1)
    generic = {"食堂", "餐厅", "饭店", "咖啡", "咖啡店", "奶茶", "茶饮", "超市",
               "图书馆", "自习室", "操场", "体育馆", "球场", "篮球场", "篮球馆",
               "羽毛球场", "乒乓球馆", "足球场", "排球场", "网球场", "游泳馆", "学习的地方"}
    for poi in load_pois():
        name = re.sub(r"\s+", "", str(poi.get("name") or ""))
        if len(name) >= 3 and name not in generic and name in tail:
            return True
        for alias in poi.get("aliases") or []:
            alias = re.sub(r"\s+", "", str(alias or ""))
            if len(alias) >= 3 and alias not in generic and alias in tail:
                return True
    return False


def query_requests_route(query: str) -> bool:
    """True when the user explicitly wants directions rather than a place shortlist."""
    # Ranking language is not an origin-destination instruction: the old
    # "由...到" pattern mistook "由近到远" for a route request.
    text = re.sub(r"[从由]近到远", "", str(query or ""))
    return bool(re.search(
        r"路线|导航|怎么走|帶我(?:去|到)|带我(?:去|到)|送我(?:去|到)|"
        r"从.{1,30}(?:到|前往)|由.{1,30}(?:到|前往)|绿意优先|绿量路线|绿色路线|规划.{0,8}(?:路线|怎么走)", text
    ))


def _search_poi_categories(subcategories: list[str] | None, poi_type: str | None,
                           keyword: str, season: str | None,
                           include_minor: bool, activities: list[str] | None = None) -> list[dict]:
    """先完整检索所有目标类别，再做跨类别去重；不受热度截断影响。"""
    categories = list(dict.fromkeys(str(item) for item in (subcategories or []) if item))
    if categories:
        records = []
        for category in categories:
            found = (search_pois(keyword, poi_type=poi_type, season=season,
                                 subcategory=category, include_minor=include_minor, limit=2000)
                     if keyword else
                     search_by_category(subcategory=category, poi_type=poi_type,
                                        season=season, include_minor=include_minor, limit=2000))
            records.extend(found)
    elif keyword:
        records = search_pois(keyword, poi_type=poi_type, season=season,
                              include_minor=include_minor, limit=2000)
    else:
        records = search_by_category(poi_type=poi_type, season=season,
                                     include_minor=include_minor, limit=2000)

    if activities:
        records = [poi for poi in records if matches_activities(poi, activities)]

    unique = []
    seen_ids = set()
    for poi in records:
        poi_id = str(poi.get("id") or "")
        normalized_name = re.sub(r"[\s\u3000\-—_()（）·]+", "", str(poi.get("name") or "")).casefold()
        if poi_id and poi_id in seen_ids:
            continue
        if poi_id:
            seen_ids.add(poi_id)
        coords = poi.get("coordinates") or {}
        try:
            lng = float(coords.get("lng", poi.get("lon", poi.get("lng"))))
            lat = float(coords.get("lat", poi.get("lat")))
            has_coords = math.isfinite(lng) and math.isfinite(lat)
        except (TypeError, ValueError):
            has_coords = False
            lng = lat = 0.0
        tokens = {
            re.sub(r"[\s\u3000\-—_()（）·]+", "", str(value or "")).casefold()
            for value in [poi.get("name"), *(poi.get("aliases") or [])]
        }
        duplicate = False
        for existing in unique:
            if (poi.get("type") != existing.get("type")
                    or poi.get("subcategory") != existing.get("subcategory")):
                continue
            old_coords = existing.get("coordinates") or {}
            try:
                old_lng = float(old_coords.get("lng", existing.get("lon", existing.get("lng"))))
                old_lat = float(old_coords.get("lat", existing.get("lat")))
                old_has_coords = math.isfinite(old_lng) and math.isfinite(old_lat)
            except (TypeError, ValueError):
                old_has_coords = False
                old_lng = old_lat = 0.0
            old_tokens = {
                re.sub(r"[\s\u3000\-—_()（）·]+", "", str(value or "")).casefold()
                for value in [existing.get("name"), *(existing.get("aliases") or [])]
            }
            common_tokens = {token for token in tokens & old_tokens if len(token) >= 3}
            if normalized_name and normalized_name == re.sub(
                    r"[\s\u3000\-—_()（）·]+", "", str(existing.get("name") or "")).casefold():
                duplicate = not (has_coords and old_has_coords) or _haversine(lat, lng, old_lat, old_lng) <= 15
            elif common_tokens and has_coords and old_has_coords:
                duplicate = _haversine(lat, lng, old_lat, old_lng) <= 15
            if duplicate:
                break
        if duplicate:
            continue
        unique.append(poi)
    return unique


_ONLINE_DINING_SUBCATEGORIES = {"restaurant", "fastfood", "coffee", "tea_drink"}


def _search_amap_dining_for_start(start_ref: dict, mode: str,
                                  subcategories: list[str] | None,
                                  *, radius_m: int = 1000) -> dict:
    """Fetch only the currently requested merchant categories around a server-resolved anchor."""
    requested = set(subcategories or []) & _ONLINE_DINING_SUBCATEGORIES
    if not requested:
        return {"status": "not_requested", "candidates": []}
    lng_wgs, lat_wgs, _name, error = _endpoint_target_wgs(start_ref, mode)
    if error or lng_wgs is None or lat_wgs is None:
        return {"status": "center_unavailable", "candidates": []}
    lng_gcj, lat_gcj = wgs84_to_gcj02(float(lng_wgs), float(lat_wgs))
    radius = max(100, min(int(radius_m), 5000))
    result = amap_poi.search_nearby(
        {"lng": lng_gcj, "lat": lat_gcj}, radius_m=radius, pages=3,
    )
    if not isinstance(result, dict) or result.get("status") != "ok":
        return {**(result if isinstance(result, dict) else {}),
                "status": (result or {}).get("status") if isinstance(result, dict) else "provider_error",
                "candidates": []}
    rows = [row for row in result.get("candidates", [])
            if isinstance(row, dict) and row.get("subcategory") in requested]
    rows = filter_reported_absent_provider_results(rows)
    return {**result, "candidates": rows, "count": len(rows),
            "has_more": bool(result.get("has_more"))}


def _diversify_candidate_categories(candidates: list[dict], subcategories: list[str] | None,
                                   *, distance_first: bool = False) -> list[dict]:
    """Balance an unspecified meal shortlist across categories while keeping each category near-first."""
    ordered = sorted(candidates, key=lambda row: (
        float(row.get("network_distance_m", row.get("distance_m", float("inf")))),
        str(row.get("name") or ""),
    ))
    if distance_first:
        return ordered
    categories = list(dict.fromkeys(
        value for value in (subcategories or []) if value in _ONLINE_DINING_SUBCATEGORIES | {"canteen"}
    ))
    if len(categories) < 2:
        return ordered
    groups = {category: [row for row in ordered if row.get("subcategory") == category]
              for category in categories}
    result, used = [], set()
    while True:
        added = False
        for category in categories:
            group = groups[category]
            while group and id(group[0]) in used:
                group.pop(0)
            if group:
                row = group.pop(0)
                used.add(id(row))
                result.append(row)
                added = True
        if not added:
            break
    result.extend(row for row in ordered if id(row) not in used)
    return result


def _amap_live_lookup_enabled() -> bool:
    if os.getenv("AMAP_POI_LOOKUP_ENABLED", "true").lower() in {"false", "0", "no"}:
        return False
    try:
        from flask import current_app, has_app_context
        return not (has_app_context() and current_app.testing)
    except (ImportError, RuntimeError):
        return True


_LOCAL_MERCHANT_SUBCATEGORIES = {"restaurant", "fastfood", "coffee", "tea_drink"}


def _live_merchant_match(name: str, known: dict | None = None):
    """Refresh a legacy merchant name against AMap without trusting its old pin."""
    rows = []
    direct = amap_poi.lookup(name, known=None)
    if direct:
        rows.append(direct)
    if known:
        center = known.get("coordinates") or {
            "lng": known.get("lon"), "lat": known.get("lat"),
        }
        nearby = amap_poi.search_nearby(
            center, keywords=name, radius_m=1000, pages=2,
        ) if center.get("lng") is not None and center.get("lat") is not None else {}
        rows.extend(nearby.get("candidates") or [])
    unique = {row.get("id"): row for row in rows if row and row.get("id")}
    matches = filter_reported_absent_provider_results(list(unique.values()))
    if known:
        return amap_poi.choose_match(name, matches, known=None)
    return amap_poi.choose_match(name, matches)


def _endpoint_target_wgs(ref: dict, mode: str):
    """解析地点/坐标的 WGS-84 目标坐标，不在此处执行路网吸附。"""
    if not isinstance(ref, dict):
        return None, None, None, {"error": "invalid_endpoint", "message": "起终点格式不正确"}
    name = (ref.get("name") or "").strip()
    if ref.get("type") == "coord":
        coord = ref.get("coordinates") or {}
        lng = coord.get("lng") if coord else None
        lat = coord.get("lat") if coord else None
        # 兼容 LLM 直接在顶层放 lng/lat 的情况
        if lng is None:
            lng = ref.get("lng")
        if lat is None:
            lat = ref.get("lat")
        if lng is not None and lat is not None:
            try:
                lng, lat = float(lng), float(lat)
            except (TypeError, ValueError):
                return None, None, None, {"error": "invalid_coord", "message": "坐标无法识别"}
            if not (math.isfinite(lng) and math.isfinite(lat)
                    and -180 <= lng <= 180 and -90 <= lat <= 90):
                return None, None, None, {"error": "invalid_coord", "message": "坐标超出有效范围"}
            return lng, lat, name or "我的位置", None
        return None, None, None, {"error": "invalid_coord", "message": "缺少有效坐标"}
    selected_id = str(ref.get("poi_id") or "").strip()
    if selected_id:
        if selected_id.startswith("amap:"):
            provider_poi = amap_poi.lookup_by_id(selected_id)
            if provider_poi is None:
                return None, None, None, {
                    "error": "online_poi_unavailable",
                    "message": "这个在线地点暂时无法重新核验，请重新搜索后选择。",
                }
            if not filter_reported_absent_provider_results([provider_poi]):
                return None, None, None, {
                    "error": "online_poi_reported_absent",
                    "message": "这个门店位置已收到错误反馈，暂不用于规划。请重新搜索附近地点。",
                }
            if name and amap_poi.choose_match(name, [provider_poi]) is None:
                return None, None, None, {
                    "error": "online_poi_identity_changed",
                    "message": "在线地点身份发生变化，请重新搜索后选择。",
                }
            coords = (provider_poi.get("navigation_coordinates")
                      or provider_poi.get("coordinates") or {})
            try:
                lng_wgs, lat_wgs = gcj02_to_wgs84(float(coords["lng"]), float(coords["lat"]))
            except (KeyError, TypeError, ValueError):
                return None, None, None, {
                    "error": "online_poi_unavailable",
                    "message": "在线地点坐标暂时无法核验，请重新搜索后选择。",
                }
            return lng_wgs, lat_wgs, provider_poi.get("name") or name or selected_id, None
        poi = next((item for item in load_pois() if item.get("id") == selected_id), None)
        if poi is None:
            return None, None, None, {"error": "poi_not_found", "message": "候选地点已不在当前主数据中"}
        if _amap_live_lookup_enabled() and poi.get("subcategory") in _LOCAL_MERCHANT_SUBCATEGORIES:
            provider_poi = _live_merchant_match(poi.get("name") or name, known=poi)
            if provider_poi is None:
                return None, None, None, {
                    "error": "online_poi_unavailable",
                    "message": "暂时无法在线核验这家商户的位置，请重试或选择其他地点。",
                }
            coords = provider_poi.get("navigation_coordinates") or provider_poi.get("coordinates") or {}
            try:
                lng_wgs, lat_wgs = gcj02_to_wgs84(float(coords["lng"]), float(coords["lat"]))
            except (KeyError, TypeError, ValueError):
                return None, None, None, {"error": "online_poi_unavailable", "message": "在线商户坐标暂时无法核验。"}
            return lng_wgs, lat_wgs, provider_poi.get("name") or poi.get("name"), None
        lng_wgs, lat_wgs = navigation_wgs(poi, mode)
        return lng_wgs, lat_wgs, poi.get("name") or name or selected_id, None
    if not name:
        return None, None, None, {"error": "missing_name", "message": "地点名为空"}
    poi, alts = find_poi_ambiguous(name)
    if poi is None:
        return None, None, None, {
            "error": "poi_not_found",
            "message": f"校内没找到「{name}」",
            "candidates": [_poi_public(a, with_coords=False) for a in (alts or [])][:5],
        }
    if _amap_live_lookup_enabled() and poi.get("subcategory") in _LOCAL_MERCHANT_SUBCATEGORIES:
        provider_poi = _live_merchant_match(poi.get("name") or name, known=poi)
        if provider_poi is None:
            return None, None, None, {
                "error": "online_poi_unavailable",
                "message": "暂时无法在线核验这家商户的位置，请重试或搜索附近地点。",
            }
        coords = provider_poi.get("navigation_coordinates") or provider_poi.get("coordinates") or {}
        try:
            lng_wgs, lat_wgs = gcj02_to_wgs84(float(coords["lng"]), float(coords["lat"]))
        except (KeyError, TypeError, ValueError):
            return None, None, None, {"error": "online_poi_unavailable", "message": "在线商户坐标暂时无法核验。"}
        return lng_wgs, lat_wgs, provider_poi.get("name") or poi.get("name"), None
    lng_wgs, lat_wgs = navigation_wgs(poi, mode)
    return lng_wgs, lat_wgs, poi["name"], None


def _endpoint_access_evidence(ref: dict, node: int, G_mode, mode: str) -> dict:
    """Report the unverified straight connector from the requested point to graph node."""
    lng_wgs, lat_wgs, display_name, error = _endpoint_target_wgs(ref, mode)
    if error:
        return {"status": "unavailable", "message": error.get("message", "端点无法核验")}
    return _snap_evidence_for_wgs(lng_wgs, lat_wgs, display_name, node, G_mode)


def _snap_evidence_for_wgs(lng_wgs, lat_wgs, display_name, node, G_mode) -> dict:
    node_lng, node_lat = get_node_coords(G_mode, node)
    distance = _haversine(lat_wgs, lng_wgs, node_lat, node_lng)
    return {
        "name": display_name,
        "snap_distance_m": round(distance, 1),
        "status": "unverified_long_connector" if distance > _REACHABILITY_MAX_ACCESS_SNAP_M
                 else "unverified_nearby_network_node",
        "access_link_verified": False,
        "access_link_basis": "straight_line_to_nearest_routable_network_node",
        "note": "起终点到路网节点之间按直线距离吸附，未核实末端是否存在实际通行连接。",
    }


def _snap_wgs_to_network(lng_wgs, lat_wgs, G_mode, display_name):
    """Snap an already-resolved WGS-84 coordinate with the same cap/evidence as endpoints."""
    try:
        lng_wgs, lat_wgs = float(lng_wgs), float(lat_wgs)
        if not (math.isfinite(lng_wgs) and math.isfinite(lat_wgs)
                and -180 <= lng_wgs <= 180 and -90 <= lat_wgs <= 90):
            raise ValueError("坐标超出有效范围")
        node = get_nearest_node(G_mode, lng_wgs, lat_wgs)
        evidence = _snap_evidence_for_wgs(lng_wgs, lat_wgs, display_name, node, G_mode)
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        return None, None, {"error": "nearest_node_failed", "message": f"最近路网节点查找失败: {exc}"}
    if evidence["snap_distance_m"] > _MAX_ENDPOINT_ACCESS_SNAP_M:
        return None, evidence, {
            "error": "endpoint_too_far_from_network",
            "message": f"「{display_name}」距可规划道路约 {round(evidence['snap_distance_m'])} 米，末端接驳无法可靠确认。请在地图上选择附近道路或校门。",
            "snap_distance_m": evidence["snap_distance_m"],
            "max_access_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
        }
    return node, evidence, None


def _resolve_endpoint(ref: dict, G_mode):
    """把 {name} 或坐标解析到路网节点，并限制未核实的末端接驳长度。

    Returns: (node_id, display_name, error_dict_or_None)
    """
    mode = G_mode.graph.get("travel_mode", "walk")
    lng_wgs, lat_wgs, display_name, error = _endpoint_target_wgs(ref, mode)
    if error:
        return None, None, error
    node, _, error = _snap_wgs_to_network(lng_wgs, lat_wgs, G_mode, display_name)
    if error:
        return None, None, error
    return node, display_name, None


def _pois_along_route(G, route_nodes):
    """沿途重要 POI（返回 GCJ-02，与前端一致）。"""
    route_coords = []
    for nid in route_nodes:
        try:
            lng, lat = get_node_coords(G, nid)
            route_coords.append((lng, lat))
        except Exception:
            continue
    if not route_coords:
        return []
    along = []
    for poi in load_pois():
        coords = poi.get("coordinates", {})
        poi_lng_wgs, poi_lat_wgs = gcj02_to_wgs84(coords.get("lng", 0), coords.get("lat", 0))
        min_dist = min((_haversine(poi_lat_wgs, poi_lng_wgs, rlat, rlng)
                        for rlng, rlat in route_coords), default=float("inf"))
        if min_dist <= _ALONG_ROUTE_THRESHOLD_M:
            imp = importance_score(poi)
            if imp < _ALONG_ROUTE_MIN_IMPORTANCE:
                continue
            flat = _flatten_poi(poi)
            flat["distance_to_route_m"] = round(min_dist, 1)
            flat["importance"] = round(imp, 2)
            along.append(flat)
    along.sort(key=lambda p: (-p["importance"], p["distance_to_route_m"]))
    return along[:_ALONG_ROUTE_LIMIT]


def _weather_snapshot():
    try:
        live = weather_mod.fetch_weather_live()
        if not live:
            return None
        return {"live": live, "impact": weather_mod.classify_weather(live)}
    except Exception as e:
        logger.warning("天气快照获取失败: %s", e)
        return None


def _weather_public(snap):
    if not snap:
        return None
    live, impact = snap["live"], snap["impact"]
    return {
        "weather": live.get("weather", ""),
        "temperature": live.get("temperature"),
        "windpower": live.get("windpower", ""),
        "slippery": impact["slippery"],
        "hot": impact["hot"],
        "low_visibility": impact["low_visibility"],
        "label": impact["label"],
        "advice": impact["advice"],
    }


def _route_payload(G, route_result, start_name, end_name, mode):
    """compute_route 结果 → 前端/LLM 可用的路径包（坐标 GCJ-02）。"""
    response_started = time.perf_counter()
    recommended_nodes = route_result["recommended"]
    shortest_nodes = route_result["shortest"]
    recommended_edges = route_result["recommended_edges"]
    shortest_edges = route_result["shortest_edges"]
    greenery_summary = path_environment_summary(
        G, recommended_nodes, recommended_edges,
    )
    payload = {
        "start_name": start_name,
        "end_name": end_name,
        "recommended": _coords_wgs_to_gcj(
            _path_to_coords(G, recommended_nodes, recommended_edges)),
        "shortest": _coords_wgs_to_gcj(
            _path_to_coords(G, shortest_nodes, shortest_edges)),
        "recommended_edge_ids": recommended_edges,
        "shortest_edge_ids": shortest_edges,
        "steps": _build_steps_gcj(
            G, recommended_nodes, mode, end_name=end_name, route_edges=recommended_edges),
        "pois": _pois_along_route(G, recommended_nodes),
        "filter_status": route_result["filter_status"],
        "overlap_rate": route_result["overlap_rate"],
        "recommended_length_m": route_result["recommended_length_m"],
        "shortest_length_m": route_result["shortest_length_m"],
        "distance_m": route_result["recommended_length_m"],
        "duration_min": route_result["duration_min"],
        "shortest_duration_min": route_result["shortest_duration_min"],
        "applied_weights": route_result.get("applied_weights"),
        "slope_avg_recommended": route_result.get("slope_avg_recommended"),
        "scenery_avg_recommended": route_result.get("scenery_avg_recommended"),
        "greenery_level_avg_recommended": (
            round(greenery_summary["greenery_level_avg"], 3)
            if greenery_summary["greenery_level_avg"] is not None else None
        ),
        "greenery_ndvi_avg_recommended": (
            round(greenery_summary["greenery_ndvi_avg"], 4)
            if greenery_summary["greenery_ndvi_avg"] is not None else None
        ),
        "greenery_coverage_recommended": round(
            greenery_summary["greenery_coverage"], 4,
        ),
        "degraded": route_result["degraded"],
        "length_capped": route_result["length_capped"],
        "hard_budget_fallback": route_result.get("hard_budget_fallback", False),
        "shortest_baseline_feasible": route_result.get("shortest_baseline_feasible", True),
        "mode": route_result["mode"],
        "speed_kmh": route_result.get("speed_kmh", MODE_SPEEDS_KMH.get(mode, 4.5)),
        "road_conditions_applied": route_result.get("road_conditions_applied"),
        "pareto_decision": route_result.get("pareto_decision"),
        "pareto_frontier": route_result.get("pareto_frontier"),
    }
    timings = normalize_timings(route_result.get("timings_ms"))
    timings["response_build"] = round(
        timings["response_build"] + (time.perf_counter() - response_started) * 1000,
        3,
    )
    payload["timings_ms"] = normalize_timings(timings)
    return payload


def _apply_ordered_budget_fallback(route_results, fallback, *, detour_cap):
    """Replace per-leg recommendations with one globally feasible edge chain."""
    selected_legs = fallback.get("legs") if isinstance(fallback, dict) else None
    if not isinstance(selected_legs, list) or len(selected_legs) != len(route_results):
        raise ValueError("整程预算搜索返回的路段数量与途经顺序不一致")
    for route_result, selected in zip(route_results, selected_legs):
        nodes = selected["nodes"]
        edges = selected["edges"]
        shortest_edges = route_result.get("shortest_edges") or []
        denominator = max(len(edges), len(shortest_edges))
        route_result.update({
            "recommended": nodes,
            "recommended_edges": edges,
            "recommended_length_m": selected["recommended_length_m"],
            "duration_min": selected["duration_min"],
            "overlap_rate": (len(set(edges) & set(shortest_edges)) / denominator
                             if denominator else 1.0),
            "slope_avg_recommended": selected["slope_avg_recommended"],
            "scenery_avg_recommended": selected["scenery_avg_recommended"],
            "degraded": selected["degraded"],
            "hard_budget_fallback": True,
            "length_capped": (
                selected["recommended_length_m"]
                > float(route_result.get("shortest_length_m") or 0)
                * max(1.0, float(detour_cap)) + 0.15
            ),
        })


def _apply_multimodal_budget_fallback(graph, segments, fallback, *, detour_cap):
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
        greenery_summary = path_environment_summary(graph, nodes, edges)
        route.update({
            "recommended": _coords_wgs_to_gcj(_path_to_coords(graph, nodes, edges)),
            "recommended_edge_ids": edges,
            "recommended_length_m": selected["distance_m"],
            "distance_m": selected["distance_m"],
            "duration_min": selected["duration_min"],
            "steps": _build_steps_gcj(
                graph, nodes, mode, end_name=route.get("end_name", ""),
                route_edges=edges,
            ),
            "pois": _pois_along_route(graph, nodes),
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


def _refresh_multimodal_composites(legs_payload):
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
        composite["steps"] = _merge_leg_steps(sublegs)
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


# ===========================================================================
# 工具执行器
# ===========================================================================

def _tool_resolve_poi(args, ctx):
    poi, alts = find_poi_ambiguous(args.get("name", ""))
    if poi:
        if _amap_live_lookup_enabled() and poi.get("subcategory") in _LOCAL_MERCHANT_SUBCATEGORIES:
            provider_poi = _live_merchant_match(poi.get("name") or args.get("name", ""), known=poi)
            if provider_poi is None:
                return {"found": False, "online_lookup_status": "unavailable",
                        "message": "本地旧商户位置不作为导航依据，在线核验暂不可用，请重试。"}, None
            provider_poi.update({"poi_id": provider_poi.get("id"), "source": "amap_online"})
            return {"found": True, "poi": _poi_public(provider_poi, with_provenance=True),
                    "online_lookup_status": "ok"}, None
        return {"found": True, "poi": _poi_public(poi, with_provenance=True)}, None
    return {
        "found": False,
        "message": f"校内没找到「{args.get('name', '')}」",
        "candidates": [_poi_public(a, with_coords=False) for a in (alts or [])][:5],
    }, None


def _tool_search_poi_candidates(args, ctx):
    context = dict(ctx) if isinstance(ctx, dict) else {}
    if context.get("_model_dialogue") is True:
        from agents.discovery import search_places_for_dialogue
        return search_places_for_dialogue(args, context)
    query = str(context.get("query") or "")
    is_catalog = is_poi_catalog_query(query)
    default_limit = 4 if args.get("start") or args.get("near_poi") else 20 if is_catalog else 10
    limit = max(1, min(int(args.get("limit", default_limit) or default_limit), 20))
    include_minor = bool(args.get("include_minor", True))
    raw_subcategories = args.get("subcategories")
    subcategories = ([str(item) for item in raw_subcategories if item]
                     if isinstance(raw_subcategories, list) else [])
    subcategory = args.get("subcategory")
    if not subcategories and subcategory:
        subcategories = [subcategory]
    activity_request = resolve_activity_query(query)
    activities = [str(value) for value in args.get("activities", []) if value] \
        if isinstance(args.get("activities"), list) else []
    if activity_request and activity_request.get("status") == "needs_clarification" and not activities:
        question = activity_request["question"]
        return {"question": question, "options": activity_request["options"]}, {
            "clarify": {"question": question, "options": activity_request["options"]}
        }
    # A structured activity from the active task takes precedence over a
    # composite query whose first textual match may describe a later stop.
    if activity_request and activity_request.get("status") == "resolved" and not activities:
        subcategories = list(activity_request.get("subcategories") or subcategories)
        activities = list(activity_request.get("activities") or activities)
    elif activities and not subcategories:
        subcategories = list(dict.fromkeys(
            category for activity in activities
            for category in ACTIVITY_SUBCATEGORIES.get(activity, ())
        ))
    inferred = infer_recommendation_subcategories(query)
    if inferred and not activities:
        subcategories = inferred
    poi_type = args.get("poi_type")
    keyword = (args.get("keyword") or "").strip()
    season = args.get("season")

    start_ref = args.get("start")
    near_name = (args.get("near_poi") or "").strip()
    if near_name and not start_ref:
        near_poi, alternatives = find_poi_ambiguous(near_name)
        if near_poi is None:
            return {"error": "poi_not_found", "message": f"无法确认附近起点「{near_name}」",
                    "alternatives": [_poi_public(item, with_coords=False) for item in alternatives]}, None
        start_ref = {"name": near_poi["name"], "type": "poi"}

    needs_origin = bool(subcategories or activities or inferred) and not is_catalog
    if (needs_origin and not start_ref and not near_name
            and not _query_has_explicit_poi_destination(query)):
        question = "你从哪里出发？可以在地图上点起点，或告诉我所在的地点，我再按路网距离推荐。"
        return {"question": question, "options": ["地图上选起点", "告诉我所在地点"]}, {
            "clarify": {"question": question, "options": ["地图上选起点", "告诉我所在地点"]}
        }

    if not start_ref and not near_name and set(subcategories) & _ONLINE_DINING_SUBCATEGORIES:
        question = "餐饮商户按实时位置查询。请告诉我搜索中心，例如“总图附近”或“梅园附近”。"
        return {"question": question, "options": ["总图附近", "梅园附近", "文理学部附近"]}, {
            "clarify": {"question": question, "options": ["总图附近", "梅园附近", "文理学部附近"]}
        }

    if start_ref:
        reachable_args = {
            "start": start_ref,
            "subcategories": subcategories or None,
            "activities": activities or None,
            "subcategory": subcategory if not subcategories else None,
            "poi_type": poi_type,
            "keyword": keyword,
            "season": season,
            "include_minor": include_minor,
            "mode": args.get("mode") or "walk",
            "constraints": args.get("constraints") or {},
            "max_distance_m": args.get("max_distance_m") or (
                1000 if set(subcategories) & (set(_ONLINE_DINING_SUBCATEGORIES) | {"canteen"}) else 10000
            ),
            "limit": limit,
        }
        result, artifact = _tool_find_reachable_places(reachable_args, context)
        if result.get("error"):
            return result, None
        candidates = result.get("candidates") or []
        for candidate in candidates:
            candidate["distance_m"] = candidate.get("network_distance_m")
            candidate["distance_basis"] = result.get("reachability_basis")
            candidate["distance_reference_name"] = result.get("start_name") or "本次搜索中心"
        result["candidate_count"] = len(candidates)
        result["count"] = len(candidates)
        result["candidates"] = candidates
        if candidates:
            if result.get("online_dining_status") not in (None, "ok", "not_requested"):
                result["message"] = (
                    "在线商户查询暂不可用；以下只列出有来源依据的校内食堂，本次没有用旧商户表补位。"
                )
            elif result.get("recommendation_order") == "category_balanced":
                result["message"] = (
                    "综合推荐先看本次路网估算距离并兼顾餐饮类别；距离是搜索中心到地点的估算，"
                    "起终点接入道路的末端通道未现场核实。"
                )
            else:
                result["message"] = (
                    "已按本次搜索中心的路网估算距离排序；起点和地点到道路的末端接驳均为直线估算，尚未核实通行。"
                )
        else:
            result["message"] = result.get("message", "校内没有找到符合条件的附近地点。")
        return result, {"candidates": candidates}

    results = _search_poi_categories(
        subcategories or None, poi_type, keyword, season, include_minor, activities=activities,
    )
    results = [poi for poi in results if has_source_backed_record(poi)]
    results.sort(key=importance_score, reverse=True)
    total_count = len(results)
    results = results[:limit]
    if not results:
        return {"candidates": [], "message": "本地目录中没有可核对来源的匹配地点；这不代表校园里不存在。"}, None

    candidates = [_poi_public(p, with_provenance=True) for p in results]
    return {
        "candidates": candidates,
        "count": len(candidates),
        "total_count": total_count,
        "has_more": total_count > len(candidates),
    }, {"candidates": candidates}


def _tool_find_reachable_places(args, ctx):
    """按已标注路网搜索候选地点，将起点与地点的接驳估算计入距离。"""
    has_distance = args.get("max_distance_m") is not None
    has_time = args.get("max_time_min") is not None
    if has_distance and has_time:
        return {"error": "invalid_reachability_budget",
                "message": "最大距离和最大时间只能选一个"}, None

    mode = args.get("mode") or "walk"
    if mode not in ("walk", "bike", "drive"):
        mode = "walk"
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
            max_distance = max_time * MODE_SPEEDS_KMH[mode] * 1000.0 / 60.0
    except (TypeError, ValueError):
        return {"error": "invalid_reachability_budget",
                "message": "距离需为 1–10000 米，时间需为 1–180 分钟"}, None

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
    scope_distance = context.get("_search_scope_distance_m") if context.get("_model_dialogue") is True else None
    scope_duration = context.get("_search_scope_duration_s") if context.get("_model_dialogue") is True else None
    if scope_distance is not None:
        try:
            scope_distance = float(scope_distance)
            if not math.isfinite(scope_distance) or not 1 <= scope_distance <= 10000:
                raise ValueError
        except (TypeError, ValueError):
            return {"error": "invalid_reachability_budget", "message": "搜索半径无效。"}, None
    if scope_duration is not None:
        try:
            scope_duration = float(scope_duration)
            if not math.isfinite(scope_duration) or scope_duration <= 0:
                raise ValueError
        except (TypeError, ValueError):
            return {"error": "invalid_reachability_budget", "message": "搜索时间上限无效。"}, None
    graph = context.get("_route_graph_snapshot")
    if graph is None:
        graph = _ensure_graph()
    if graph is None:
        return {"error": "network_unavailable", "message": "校园路网暂时不可用"}, None
    mode_graph = get_routing_index(graph).for_mode(mode).graph
    start_node, start_name, error = _resolve_endpoint(start_ref, mode_graph)
    if error:
        return error, None

    try:
        active_conditions = (context["_route_conditions_snapshot"]
                             if "_route_conditions_snapshot" in context
                             else list_conditions(strict=True))
    except Exception:
        logger.exception("读取路况失败，拒绝按错误的可达范围推荐地点")
        return {"error": "road_conditions_unavailable", "message": "当前路况暂时无法确认，附近地点候选暂不可核实。"}, None
    try:
        mode_graph, road_penalties, _, conditions_applied = apply_conditions_to_graph(
            mode_graph, active_conditions, mode, strict=True,
        )
    except RoadConditionsUnavailableError:
        logger.exception("路况事件无法匹配当前路网，拒绝生成可达地点结果")
        return {"error": "road_conditions_unavailable",
                "message": "当前管制信息无法与路网对应，附近地点暂不可核实。"}, None
    from spatial.routing import _filter_by_constraints
    constraints = args.get("constraints") or {}
    if not isinstance(constraints, dict):
        return {"error": "invalid_constraints", "message": "通行约束格式不正确"}, None
    if ("avoid_steps" in constraints
            and not isinstance(constraints["avoid_steps"], bool)):
        return {"error": "invalid_constraints", "message": "avoid_steps 必须是布尔值"}, None
    if ("require_verified_accessibility" in constraints
            and not isinstance(constraints["require_verified_accessibility"], bool)):
        return {"error": "invalid_constraints", "message": "无障碍核验要求必须是布尔值。"}, None
    if constraints.get("require_verified_accessibility"):
        return {"error": "accessibility_unverified",
                "message": "地点与道路的接驳及全程无障碍信息尚未核实，暂不能确认满足该要求。"}, None
    try:
        route_distance_limit = positive_budget(constraints, "max_distance_m")
        route_duration_limit = positive_budget(constraints, "max_duration_s")
    except ValueError:
        return {"error": "invalid_constraints", "message": "路线距离或时间上限无效。"}, None
    filtered_graph, filter_status, _ = _filter_by_constraints(mode_graph, constraints)
    tagged_steps_before = {
        (u, v, k) for u, v, k, data in mode_graph.edges(keys=True, data=True)
        if "steps" in str(data.get("highway", "")).lower().split(";")
        or (isinstance(data.get("highway"), (list, tuple)) and "steps" in data.get("highway"))
    }
    tagged_steps_after = {
        (u, v, k) for u, v, k in filtered_graph.edges(keys=True)
    }
    known_tagged_steps_filtered = len(tagged_steps_before - tagged_steps_after)
    avoid_steps_requested = bool(constraints.get("avoid_steps", False))
    if start_node not in filtered_graph:
        return {"error": "start_unreachable",
                "message": f"起点「{start_name}」在当前出行方式或管制条件下无法接入路网"}, None

    start_access = _endpoint_access_evidence(start_ref, start_node, filtered_graph, mode)
    try:
        start_access_distance = float(start_access["snap_distance_m"])
    except (KeyError, TypeError, ValueError):
        return {"error": "start_access_unavailable",
                "message": "起点到可规划道路的接驳距离暂时无法核实，附近地点候选暂不可用。"}, None
    if not math.isfinite(start_access_distance):
        return {"error": "start_access_unavailable",
                "message": "起点到可规划道路的接驳距离暂时无法核实，附近地点候选暂不可用。"}, None

    from spatial.routing import _edge_duration_min

    # A time-limited request needs a fastest path, not a distance cutoff at the
    # nominal speed. For distance-limited requests preserve the existing
    # shortest-distance ranking, but estimate time along that same path.
    by_time = max_time is not None
    meters_per_minute = MODE_SPEEDS_KMH[mode] * 1000.0 / 60.0

    def selected_edge_metrics(u, v, edges, prefer_time=None):
        choices = []
        for key, data in edges.items():
            length = float(data["length"])
            duration = _edge_duration_min(data, mode, road_penalties.get((u, v, key)))
            if not math.isfinite(length) or length < 0 or not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid edge length or duration")
            choices.append((length, duration))
        if not choices:
            raise ValueError("missing road edge")
        if prefer_time is None:
            prefer_time = by_time
        return min(choices, key=(lambda item: (item[1], item[0])) if prefer_time else
                   (lambda item: (item[0], item[1])))

    def path_weight(u, v, edges):
        length, duration = selected_edge_metrics(u, v, edges)
        return duration if by_time else length

    def satisfies_route_budget(distance, duration):
        # Match the route verifier's distance and displayed-time tolerances.
        return ((route_distance_limit is None or distance <= route_distance_limit + 0.15)
                and (route_duration_limit is None or round(duration, 1) * 60 <= route_duration_limit + 3))

    start_access_time = start_access_distance / meters_per_minute
    cutoff = max(0.0, (max_time - start_access_time) if by_time
                 else (max_distance - start_access_distance))
    try:
        _costs, paths = nx.single_source_dijkstra(
            filtered_graph, start_node, cutoff=cutoff, weight=path_weight,
        )
        fastest_bounds = (nx.single_source_dijkstra_path_length(
            filtered_graph, start_node, cutoff=(route_duration_limit + 6) / 60,
            weight=lambda u, v, edges: selected_edge_metrics(u, v, edges, True)[1],
        ) if not by_time and route_duration_limit is not None else None)
        shortest_bounds = (nx.single_source_dijkstra_path_length(
            filtered_graph, start_node, cutoff=route_distance_limit + 0.15,
            weight=lambda u, v, edges: selected_edge_metrics(u, v, edges, False)[0],
        ) if by_time and route_distance_limit is not None else None)
    except (nx.NodeNotFound, nx.NetworkXError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("可达地点搜索失败: %s", exc, exc_info=True)
        return {"error": "reachability_failed", "message": "附近地点暂时查不到，请稍后重试"}, None

    subcategory = args.get("subcategory")
    raw_subcategories = args.get("subcategories")
    subcategories = ([str(item) for item in raw_subcategories if item]
                     if isinstance(raw_subcategories, list) else [])
    if not subcategories and subcategory:
        subcategories = [subcategory]
    if not subcategories and not args.get("activities"):
        subcategories = infer_recommendation_subcategories(
            (ctx or {}).get("query", "") if isinstance(ctx, dict) else ""
        ) or []
    query = (ctx or {}).get("query", "") if isinstance(ctx, dict) else ""
    activity_request = resolve_activity_query(query)
    activities = ([str(value) for value in args.get("activities", []) if value]
                  if isinstance(args.get("activities"), list) else [])
    if activity_request and activity_request.get("status") == "needs_clarification" and not activities:
        question = activity_request["question"]
        return {"question": question, "options": activity_request["options"]}, {
            "clarify": {"question": question, "options": activity_request["options"]}
        }
    if activity_request and activity_request.get("status") == "resolved" and not activities:
        activities = list(activity_request.get("activities") or activities)
        subcategories = list(activity_request.get("subcategories") or subcategories)
    elif activities and not subcategories:
        subcategories = list(dict.fromkeys(
            category for activity in activities
            for category in ACTIVITY_SUBCATEGORIES.get(activity, ())
        ))
    poi_type = args.get("poi_type")
    keyword = (args.get("keyword") or "").strip()
    include_minor = bool(args.get("include_minor", True))
    season = args.get("season")
    supplied_pool = context.get("_candidate_pool") if isinstance(context, dict) else None
    places = (deepcopy(supplied_pool) if isinstance(supplied_pool, list) else
              _search_poi_categories(subcategories or None, poi_type, keyword, season,
                                      include_minor, activities=activities))
    model_pool = isinstance(supplied_pool, list) and isinstance(context, dict) and context.get("_model_dialogue") is True
    excluded_candidate_ids = (set(context.get("_excluded_candidate_ids") or [])
                              if model_pool else set())
    places = [poi for poi in places if (
        has_source_backed_record(poi) or (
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
    if set(subcategories) & _ONLINE_DINING_SUBCATEGORIES and not isinstance(supplied_pool, list):
        local_canteens = [poi for poi in places if poi.get("subcategory") == "canteen"
                          and has_source_backed_record(poi)]
        online_dining = _search_amap_dining_for_start(
            start_ref, mode, subcategories, radius_m=min(int(max_distance), 5000),
        )
        places = local_canteens + list(online_dining.get("candidates") or [])

    reachable = []
    excluded_long_access = 0
    for poi in places:
        coords = poi.get("coordinates") or {}
        try:
            poi_lng_gcj = float(coords.get("lng", poi.get("lon", poi.get("lng"))))
            poi_lat_gcj = float(coords.get("lat", poi.get("lat")))
            poi_lng_wgs, poi_lat_wgs = gcj02_to_wgs84(poi_lng_gcj, poi_lat_gcj)
            node = get_nearest_node(filtered_graph, poi_lng_wgs, poi_lat_wgs)
            if node not in paths:
                continue
            if ((fastest_bounds is not None and node not in fastest_bounds)
                    or (shortest_bounds is not None and node not in shortest_bounds)):
                continue
            node_lng, node_lat = get_node_coords(filtered_graph, node)
            access_distance = _haversine(poi_lat_wgs, poi_lng_wgs, node_lat, node_lng)
            if access_distance > _REACHABILITY_MAX_ACCESS_SNAP_M:
                excluded_long_access += 1
                continue
        except (TypeError, ValueError, KeyError, RuntimeError):
            continue
        try:
            path = paths[node]
            path_metrics = [selected_edge_metrics(u, v, filtered_graph.get_edge_data(u, v))
                            for u, v in zip(path, path[1:])]
            network_path_distance = sum(item[0] for item in path_metrics)
            network_path_time = sum(item[1] for item in path_metrics)
            access_distance_total = start_access_distance + access_distance
            if scope_distance is not None and access_distance_total > scope_distance:
                continue
            access_duration_s = access_distance_total / meters_per_minute * 60.0
            if scope_duration is not None and access_duration_s > scope_duration:
                continue
            within_scope = (scope_distance is None or
                            network_path_distance + access_distance_total <= scope_distance + 1e-9)
            within_time = (scope_duration is None or
                           network_path_time * 60.0 + access_duration_s <= scope_duration + 1e-9)
            constrained = (route_distance_limit is not None or route_duration_limit is not None
                           or scope_distance is not None or scope_duration is not None)
            if constrained and (not satisfies_route_budget(network_path_distance, network_path_time)
                                or not within_scope or not within_time):
                if ((not by_time and route_distance_limit is not None
                     and network_path_distance > route_distance_limit + 0.15)
                        or (by_time and route_duration_limit is not None
                            and round(network_path_time, 1) * 60 > route_duration_limit + 3)):
                    continue
                # The shortest-distance and fastest paths may be different. A
                # candidate is eligible only if one path meets both limits.
                from spatial.routing import _budgeted_path

                graph_distance_limit = (None if by_time else max_distance - access_distance_total)
                graph_duration_limit = ((max_time - access_distance_total / meters_per_minute) * 60
                                        if by_time else None)
                if scope_duration is not None:
                    scope_graph_duration = scope_duration - access_duration_s
                    graph_duration_limit = (min(graph_duration_limit, scope_graph_duration)
                                            if graph_duration_limit is not None else scope_graph_duration)
                if scope_distance is not None:
                    scope_graph_limit = scope_distance - access_distance_total
                    graph_distance_limit = (min(graph_distance_limit, scope_graph_limit)
                                            if graph_distance_limit is not None else scope_graph_limit)
                if route_distance_limit is not None:
                    graph_distance_limit = min(graph_distance_limit, route_distance_limit) if graph_distance_limit is not None else route_distance_limit
                if route_duration_limit is not None:
                    graph_duration_limit = min(graph_duration_limit, route_duration_limit) if graph_duration_limit is not None else route_duration_limit
                if ((graph_distance_limit is not None and graph_distance_limit < 0)
                        or (graph_duration_limit is not None and graph_duration_limit < 0)):
                    continue
                def path_result(edges):
                    metrics = [selected_edge_metrics(u, v, {key: filtered_graph[u][v][key]})
                               for u, v, key in edges]
                    distance = sum(item[0] for item in metrics)
                    duration = sum(item[1] for item in metrics)
                    if (satisfies_route_budget(distance, duration)
                            and (by_time or distance + access_distance_total <= max_distance + 1e-9)
                            and (scope_distance is None or distance + access_distance_total <= scope_distance + 1e-9)
                            and (scope_duration is None or duration * 60.0 + access_duration_s <= scope_duration + 1e-9)
                            and (not by_time or duration + access_distance_total / meters_per_minute <= max_time + 1e-9)):
                        return distance, duration
                    return None

                search_args = {"mode": mode, "penalty_map": road_penalties,
                               "duration_penalty_map": road_penalties, "edge_weight": path_weight,
                               "max_distance_m": graph_distance_limit, "max_duration_s": graph_duration_limit}
                first = _budgeted_path(filtered_graph, start_node, node, **search_args)
                if first is None:
                    continue
                first_result = path_result(first[1])
                if first_result is not None:
                    feasible = [first_result]
                else:
                    frontier = _budgeted_path(filtered_graph, start_node, node, return_frontier=True, **search_args)
                    feasible = [value for candidate_path in frontier
                                if (value := path_result(candidate_path["edges"])) is not None]
                if not feasible:
                    continue
                network_path_distance, network_path_time = min(
                    feasible, key=(lambda item: (item[1], item[0])) if by_time else
                    (lambda item: (item[0], item[1])),
                )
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
        public = _poi_public(poi, with_provenance=True)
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
    reachable = _diversify_candidate_categories(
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
        "max_access_snap_m": _REACHABILITY_MAX_ACCESS_SNAP_M,
        "excluded_long_access_count": excluded_long_access,
        "avoid_steps_requested": avoid_steps_requested,
        "known_tagged_steps_filtered": known_tagged_steps_filtered if avoid_steps_requested else 0,
        "step_access_status": (
            "known_tagged_steps_filtered_unknown_edges_unverified"
            if avoid_steps_requested else "not_requested"
        ),
        "remaining_step_access_verified": False if avoid_steps_requested else None,
        "road_conditions_applied": conditions_applied,
        "data_version": _data_version_for_graph(graph),
        "road_condition_version": current_road_condition_version(active_conditions),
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


def _tool_compare_routes(args, ctx):
    """Compare fixed strategy routes and a verified exact Pareto frontier."""
    context, snapshot_error = _prepare_route_context(
        ctx, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None

    alternatives = []
    unavailable = []
    pareto_frontier = None
    start_name = end_name = None
    for strategy, label in _COMPARISON_STRATEGIES:
        route_args = dict(args)
        route_args["strategy"] = strategy
        route_args["_skip_pareto"] = True
        if strategy in {"flat", "greenery"}:
            route_args["include_pareto_frontier"] = True
            route_args["frontier_detour_cap"] = 1.25
        route, _artifact = _tool_plan_route(route_args, context)
        if not isinstance(route, dict) or route.get("error"):
            reason = (route.get("message", "该策略暂时无法生成路线")
                      if isinstance(route, dict) else "路线结果格式无效")
            unavailable.append({"strategy": strategy, "label": label, "reason": reason})
            if (strategy in {"flat", "greenery"} and isinstance(route, dict)
                    and route.get("error") == "route_search_incomplete"):
                pareto_frontier = {
                    "status": "incomplete", "reason": reason,
                    "field_truth_verified": False,
                }
            continue
        if strategy in {"flat", "greenery"} and isinstance(route.get("pareto_frontier"), dict):
            pareto_frontier = route["pareto_frontier"]
        try:
            distance = float(route.get("recommended_length_m", route.get("distance_m")))
            if not math.isfinite(distance) or distance < 0:
                raise ValueError
        except (TypeError, ValueError):
            unavailable.append({"strategy": strategy, "label": label, "reason": "路线缺少有效距离"})
            continue
        if start_name is None:
            start_name, end_name = route.get("start_name"), route.get("end_name")
        duration = route.get("duration_min")
        try:
            duration = float(duration) if duration is not None else None
            if duration is not None and (not math.isfinite(duration) or duration < 0):
                duration = None
        except (TypeError, ValueError):
            duration = None
        alternatives.append({
            "strategy": strategy,
            "label": label,
            "distance_m": round(distance),
            "duration_min": round(duration, 1) if duration is not None else None,
            "slope_level_avg": route.get("slope_avg_recommended"),
            "scenery_level_avg": route.get("scenery_avg_recommended"),
            "greenery_level_avg": route.get("greenery_level_avg_recommended"),
            "greenery_ndvi_avg": route.get("greenery_ndvi_avg_recommended"),
            "greenery_coverage": route.get("greenery_coverage_recommended"),
            "weights": route.get("applied_weights"),
        })

    shortest = next((item["distance_m"] for item in alternatives
                     if item["strategy"] == "shortest"), None)
    for item in alternatives:
        delta = item["distance_m"] - shortest if shortest is not None else None
        item["distance_delta_from_shortest_m"] = delta
        item["detour_ratio"] = round(item["distance_m"] / shortest, 3) if shortest else None

    start_arg = args.get("start") if isinstance(args.get("start"), dict) else {}
    end_arg = args.get("end") if isinstance(args.get("end"), dict) else {}
    start_name = start_name or start_arg.get("name") or "起点"
    end_name = end_name or end_arg.get("name") or "终点"
    result = {
        "status": ("unavailable" if not alternatives else
                   "complete" if not unavailable else "partial"),
        "start_name": start_name,
        "end_name": end_name,
        "mode": args.get("mode") or "walk",
        "alternatives": alternatives,
        "unavailable": unavailable,
        "pareto_frontier": pareto_frontier or {
            "status": "unavailable",
            "reason": "没有完成可独立核验的多目标路线搜索。",
            "field_truth_verified": False,
        },
        "evidence": {
            "data_version": _data_version_for_graph(context["_route_graph_snapshot"]),
            "road_condition_version": route_state_module.current_road_condition_version(
                context["_route_conditions_snapshot"]
            ),
            "geometry_crs": "GCJ-02",
            "distance_basis": "所选路线边的路网长度",
            "duration_basis": "速度模型估算，不含实时拥堵 ETA",
        },
        "comparison_basis": "相同起终点、出行方式、硬约束、路网/路况与天气快照；距离按所选路网边计算，时间为估算值。",
        "selection_note": "此结果仅供比较，没有改变当前地图路线；用户选定策略后再单独规划。",
    }
    if not alternatives:
        result.update({
            "error": "route_comparison_unavailable",
            "message": "四种路线都无法生成，请检查起终点、出行方式和硬约束。",
        })
    return result, {"route_comparison": result}


def _tool_get_place_details(args, ctx):
    requested = str(args.get("name") or "").strip()
    poi, alternatives = find_poi_ambiguous(requested)
    if not poi:
        return {
            "found": False,
            "requested_name": requested,
            "source_status": "not_found_in_current_campus_master",
            "message": "当前校园地点主数据没有匹配到该名称；这不等于现实中该地点不存在。可核对别名或补充地点资料。",
            "candidates": [_poi_public(item, with_coords=False) for item in (alternatives or [])[:5]],
            "opening_hours": "unknown",
            "accessibility": "unknown",
            "data_version": _data_version_for_graph(None),
        }, None

    place = _poi_public(poi, with_provenance=True)
    coordinates = poi.get("coordinates") or {}
    opening_hours = poi.get("opening_hours")
    if isinstance(opening_hours, str) and opening_hours.strip().lower() in {"", "unknown", "未知", "未登记"}:
        opening_hours = None
    place.update({
        "poi_id": poi.get("id"),
        "aliases": list(poi.get("aliases") or []),
        "campus": poi.get("campus"),
        "source_refs": list(poi.get("source_refs") or [])[:10],
        "verification_status": poi.get("verification_status") or "legacy_unverified",
        "coordinate_verification_status": poi.get("coordinate_verification_status") or "unknown",
        "opening_hours": {"status": "known", "value": opening_hours}
        if opening_hours else {"status": "unknown", "value": None},
        "accessibility": poi.get("accessibility") or "unknown",
        "location_crs": poi.get("coordinate_crs") or "GCJ-02",
        "data_source": "校园 POI 主数据；source_refs 标注其来源",
        "data_version": _data_version_for_graph(None),
    })
    if place.get("lng") is None:
        place["lng"] = poi.get("lon", coordinates.get("lng"))
    if place.get("lat") is None:
        place["lat"] = poi.get("lat", coordinates.get("lat"))
    return {"found": True, "place": place}, None


def _plan_common(args, ctx):
    """公共准备：路网、方式过滤、天气。返回 (G, G_mode, mode, weather_info)。"""
    context = ctx if isinstance(ctx, dict) else {}
    G = context.get("_route_graph_snapshot") or _ensure_graph()
    mode = args.get("mode") or "walk"
    if mode not in ("walk", "bike", "drive"):
        mode = "walk"
    G_mode = get_routing_index(G).for_mode(mode).graph
    snap = (context.get("_route_weather_snapshot")
            if "_route_weather_snapshot" in context else _weather_snapshot())
    return G, G_mode, mode, (snap["live"] if snap else None)


def _prepare_route_context(ctx, *, route_modes=None, include_event_history=False,
                           load_current_weather=True):
    """Freeze graph, active events and weather once for a complete spatial run."""
    context = dict(ctx) if isinstance(ctx, dict) else {}
    graph = context.get("_route_graph_snapshot")
    if graph is None:
        graph = _ensure_graph()
    if graph is None:
        return None, {"error": "network_unavailable", "message": "校园路网暂时不可用。"}
    context["_route_graph_snapshot"] = graph
    context.setdefault("_route_plan_now_epoch", time.time())
    if "_route_conditions_snapshot" not in context:
        try:
            context["_route_conditions_snapshot"] = list_conditions(strict=True)
        except Exception:
            logger.exception("读取路况快照失败，拒绝使用可能过期或漏封路的路线数据")
            return None, {"error": "road_conditions_unavailable", "message": "当前路况暂时无法确认，无法可靠规划路线。"}
    # Registry version and the effective route input serve different purposes:
    # temporal routing projects events onto individual edges and live traffic
    # contributes transient costs. Neither is the published event registry.
    context.setdefault(
        "_route_registry_version",
        current_road_condition_version([
            condition for condition in context["_route_conditions_snapshot"]
            if not (isinstance(condition, dict)
                    and isinstance(condition.get("source"), dict)
                    and condition["source"].get("kind") == "amap_live_traffic")
        ]),
    )
    if include_event_history and "_route_event_history_snapshot" not in context:
        try:
            history = list_conditions(include_inactive=True, strict=True)
            history = [
                condition for condition in history
                if not (isinstance(condition, dict) and condition.get("revoked_at"))
            ]
            by_id = {condition.get("id"): condition for condition in history
                     if isinstance(condition, dict) and condition.get("id") is not None}
            anonymous = [condition for condition in history
                         if not isinstance(condition, dict) or condition.get("id") is None]
            for condition in context.get("_route_conditions_snapshot") or []:
                if not isinstance(condition, dict) or condition.get("revoked_at"):
                    continue
                source = condition.get("source") if isinstance(condition.get("source"), dict) else {}
                if source.get("kind") == "amap_live_traffic":
                    continue
                identifier = condition.get("id")
                if identifier is None:
                    anonymous.append(condition)
                else:
                    by_id[identifier] = condition
            context["_route_event_history_snapshot"] = [*by_id.values(), *anonymous]
        except Exception:
            logger.exception("读取定时路况事件快照失败，拒绝忽略可能影响出发时刻的管制")
            return None, {
                "error": "road_conditions_unavailable",
                "message": "定时路况事件暂时无法确认，本次不能安全核对计划出发时刻。",
            }
    modes = set()
    if isinstance(route_modes, str):
        modes.add(route_modes)
    elif isinstance(route_modes, (list, tuple, set)):
        modes.update(mode for mode in route_modes if isinstance(mode, str))
    if "drive" in modes:
        from spatial import live_traffic
        import config

        checked_at = context.get("_route_live_traffic_checked_at", 0)
        try:
            cache_ttl = max(15, int(config.AMAP_TRAFFIC_CACHE_TTL_SECONDS))
        except (AttributeError, TypeError, ValueError):
            cache_ttl = 60
        if (context.get("_route_live_traffic_loaded")
                and time.time() - float(checked_at or 0) < cache_ttl):
            pass
        else:
            base_conditions = [
                condition for condition in context["_route_conditions_snapshot"]
                if not (isinstance(condition, dict)
                        and isinstance(condition.get("source"), dict)
                        and condition["source"].get("kind") == "amap_live_traffic")
            ]
            snapshot = live_traffic.fetch_live_traffic()
            matched = {}
            if snapshot.get("status") == "ok" and snapshot.get("freshness") == "fresh":
                try:
                    drive_graph = get_routing_index(graph).for_mode("drive").graph
                    matched = live_traffic.match_traffic_roads(
                        drive_graph, snapshot.get("roads") or [],
                        fetched_at_epoch=snapshot.get("fetched_at_epoch"),
                        freshness=snapshot.get("freshness"),
                    )
                    context["_route_conditions_snapshot"] = base_conditions + matched["conditions"]
                    status = "ok"
                except Exception as error:
                    logger.warning("实时交通道路匹配失败 (%s)", type(error).__name__)
                    context["_route_conditions_snapshot"] = base_conditions
                    status = "mapping_unavailable"
            else:
                context["_route_conditions_snapshot"] = base_conditions
                status = snapshot.get("status", "unavailable")
            context["_route_live_traffic_summary"] = {
                "status": status,
                "source_label": live_traffic.SOURCE_LABEL,
                "fetched_at": snapshot.get("fetched_at"),
                "freshness": snapshot.get("freshness"),
                "age_seconds": snapshot.get("age_seconds"),
                "roads_count": int(snapshot.get("roads_count", 0) or 0),
                "matched_road_count": int(matched.get("matched_road_count", 0) or 0),
                "matched_edge_count": int(matched.get("matched_edge_count", 0) or 0),
                "unmatched_road_count": int(matched.get("unmatched_road_count", 0) or 0),
                "slowdown_segments_available": int(matched.get("conditions_count", 0) or 0),
                **({"condition_version": live_traffic.condition_version(
                    matched.get("conditions") or [],
                )} if status == "ok" else {}),
                "coverage_note": snapshot.get("coverage_note") or (
                    "实时交通暂不可用，本次路线仅使用已核实道路事件。"
                ),
                **({"error_code": snapshot.get("error_code")} if snapshot.get("error_code") else {}),
            }
            context["_route_live_traffic_loaded"] = True
            context["_route_live_traffic_checked_at"] = time.time()
            if isinstance(ctx, dict):
                ctx["_route_conditions_snapshot"] = context["_route_conditions_snapshot"]
                ctx["_route_live_traffic_summary"] = context["_route_live_traffic_summary"]
                ctx["_route_live_traffic_loaded"] = True
                ctx["_route_live_traffic_checked_at"] = context["_route_live_traffic_checked_at"]
    if not load_current_weather:
        context["_route_weather_snapshot"] = {"live": None}
        if isinstance(ctx, dict):
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]
    elif "_route_weather_snapshot" not in context:
        try:
            context["_route_weather_snapshot"] = _weather_snapshot()
        except Exception:
            logger.exception("读取天气快照失败；本次路线不应用天气成本")
            context["_route_weather_snapshot"] = None
        if isinstance(ctx, dict):
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]
    if include_event_history:
        historical = context.get("_route_event_history_snapshot") or []
        provider_snapshot = [
            condition for condition in context.get("_route_conditions_snapshot") or []
            if isinstance(condition, dict)
            and isinstance(condition.get("source"), dict)
            and condition["source"].get("kind") == "amap_live_traffic"
        ]
        context["_route_condition_version_snapshot"] = [*historical, *provider_snapshot]
        if isinstance(ctx, dict):
            ctx["_route_event_history_snapshot"] = context["_route_event_history_snapshot"]
            ctx["_route_condition_version_snapshot"] = context["_route_condition_version_snapshot"]
            ctx["_route_plan_now_epoch"] = context["_route_plan_now_epoch"]
    return context, None


def _strategy_for_args(args, ctx=None, end_poi=None):
    explicit = args.get("strategy") or args.get("strategy_name")
    raw_weights = args.get("weights")
    context = ctx if isinstance(ctx, dict) else {}
    if explicit is None and context.get("query"):
        explicit = detect_strategy_hint(context["query"])
    elif explicit is None and raw_weights is not None:
        explicit = "custom"
    return select_route_strategy(
        query=context.get("query", ""),
        end_poi=end_poi,
        explicit_strategy=explicit,
        strategy_source=args.get("strategy_source", "explicit_nl"),
        profile=context.get("profile"),
        custom_weights=raw_weights,
    )


def _attach_route_state(
    payload, route_kind, args, ctx, graph, decision, start, end,
    *, via=None, tour=None, legs=None, travel_mode="walk",
):
    data_version = _data_version_for_graph(graph)
    condition_snapshot = ((ctx or {}).get("_route_conditions_snapshot")
                          if isinstance(ctx, dict) else None)
    condition_version = route_state_module.current_road_condition_version(condition_snapshot)
    payload["route_state"] = build_route_state(
        route_kind=route_kind,
        original_query=(ctx or {}).get("query", "") if isinstance(ctx, dict) else "",
        start=start,
        end=end,
        via=via,
        tour=tour,
        legs=legs or [],
        travel_mode=travel_mode,
        hard_constraints=args.get("constraints") or {},
        strategy=decision.as_dict(),
        data_version=data_version,
        road_condition_version=condition_version,
    )
    payload["evidence"] = {
        "network_source": "武汉大学校园主路网（OSM 与校方数据融合）",
        "poi_source": "项目校园 POI 主数据",
        "data_version": data_version,
        "road_condition_version": condition_version,
        "geometry_crs": "GCJ-02",
        "distance_basis": "所选路线边的路网长度",
        "duration_basis": "路网长度与出行方式速度模型估算；不是实时导航 ETA",
        "attribute_caveat": "坡度、景观和无障碍字段可能缺测或为派生值；degraded 与通行约束状态须一并查看。",
    }
    traffic = ctx.get("_route_live_traffic_summary") if isinstance(ctx, dict) else None
    if isinstance(traffic, dict):
        payload["live_traffic"] = dict(traffic)
    return payload


def _annotate_live_traffic_route_effects(payload):
    """Report how many returned traffic notices overlap the selected route."""
    summary = payload.get("live_traffic") if isinstance(payload, dict) else None
    if not isinstance(summary, dict):
        return
    notices = payload.get("route_events")
    summary["matched_segments_on_recommended_route"] = sum(
        1 for notice in notices or []
        if isinstance(notice, dict) and notice.get("source_label") == "高德实时交通态势"
    )


def _route_variant(payload: dict, path_name: str) -> dict:
    if path_name == "recommended":
        return payload
    variant = dict(payload)
    variant["recommended_edge_ids"] = payload.get("shortest_edge_ids")
    variant["recommended_length_m"] = payload.get("shortest_length_m")
    variant["recommended"] = payload.get("shortest")
    variant["duration_min"] = payload.get("shortest_duration_min")
    if isinstance(payload.get("legs"), list):
        variant["legs"] = [_route_variant(leg, path_name) if isinstance(leg, dict) else leg
                           for leg in payload["legs"]]
    return variant


def _verification_failure_message(report, fallback):
    issues = {issue.split(":", 1)[-1] for issue in report.get("issues", [])}
    if issues & {"distance_budget_exceeded", "duration_budget_exceeded"}:
        return "整条路线超过你设定的距离或时间上限，本次不将其作为符合要求的路线展示。"
    if "accessibility_unverified" in issues:
        return "当前道路或末端接驳缺少已核实的无障碍证据，无法保证满足要求。"
    return fallback


def _merge_display_geometry_check(report, geometry_error=None):
    checks = report.setdefault("checks", {})
    if geometry_error is None:
        checks["display_geometry"] = {"status": "pass", "issues": []}
        return

    status = geometry_error.get("status") if isinstance(geometry_error, dict) else "unknown"
    issues = list(geometry_error.get("issues") or []) if isinstance(geometry_error, dict) else []
    checks["display_geometry"] = {"status": status, "issues": issues}
    report_issues = report.setdefault("issues", [])
    for issue in issues:
        if issue not in report_issues:
            report_issues.append(issue)
    report["unknowns"] = list(report.get("unknowns") or [])
    report["violations"] = list(report.get("violations") or [])
    destination = report["unknowns"] if status == "unknown" else report["violations"]
    for issue in issues:
        if issue not in destination:
            destination.append(issue)
    if status != "pass":
        report["status"] = (
            "unknown" if status == "unknown" and not report["violations"] else "fail"
        )
        report["valid"] = False


def _duration_snapshot(context):
    snapshot = context.get("_route_weather_snapshot") if isinstance(context, dict) else None
    if not isinstance(context, dict) or "_route_weather_snapshot" not in context:
        return False, None
    return True, snapshot.get("live") if isinstance(snapshot, dict) else None


def _audit_tool_route(graph, payload: dict, context: dict, ordered_nodes: list, kind: str):
    reports = {}
    duration_context_available, weather_info = _duration_snapshot(context)
    for path_name in ("recommended", "shortest"):
        variant = _route_variant(payload, path_name)
        enforce_budgets = (path_name == "recommended"
                           or payload.get("shortest_baseline_feasible") is not False)
        if kind == "direct":
            report = verify_route_result(
                graph, variant, road_conditions=context.get("_route_conditions_snapshot"),
                expected_start_node=ordered_nodes[0], expected_end_node=ordered_nodes[-1],
                enforce_budgets=enforce_budgets,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
        else:
            report = verify_ordered_route_result(
                graph, variant, road_conditions=context.get("_route_conditions_snapshot"),
                expected_nodes=ordered_nodes,
                enforce_budgets=enforce_budgets,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
        reports[path_name] = report
        if report["status"] != "pass":
            return {
                "error": ("route_verification_unknown" if report["status"] == "unknown"
                          else "route_verification_failed"),
                "message": _verification_failure_message(
                    report, "路线结果与当前路网、路况或通行约束无法核对，本次不展示路线。",
                ),
                "route_verification": {**report, "path": path_name},
            }
        for leg_index, leg in enumerate(variant.get("legs") or [variant], start=1):
            geometry = verify_display_geometry(
                graph, leg.get("recommended_edge_ids"), leg.get("recommended"),
            )
            if geometry["status"] != "pass":
                issue_prefix = f"leg_{leg_index}:" if kind != "direct" else ""
                geometry_error = {
                    "status": geometry["status"],
                    "issues": [issue_prefix + issue for issue in geometry["issues"]],
                }
                _merge_display_geometry_check(report, geometry_error)
                return {
                    "error": "route_verification_unknown" if geometry["status"] == "unknown"
                             else "route_verification_failed",
                    "message": "路线画线与实际选用道路不一致，本次不展示路线。",
                    "route_verification": {**report, "path": path_name},
                }
        _merge_display_geometry_check(report)

    pareto = payload.get("pareto_frontier")
    pareto_public = None
    if kind == "direct" and isinstance(pareto, dict) and pareto.get("status") == "complete":
        raw_alternatives = pareto.get("alternatives")
        if not isinstance(raw_alternatives, list) or not raw_alternatives:
            return {
                "error": "route_frontier_verification_failed",
                "message": "多目标路线集合为空或结构无效，本次不展示路线比较。",
            }
        verified_alternatives = []
        for index, alternative in enumerate(raw_alternatives, start=1):
            if not isinstance(alternative, dict):
                return {
                    "error": "route_frontier_verification_failed",
                    "message": "多目标路线候选结构无效，本次不展示路线比较。",
                }
            variant = {
                "recommended_edge_ids": alternative.get("edges"),
                "recommended_length_m": alternative.get("distance_m"),
                "duration_min": alternative.get("duration_min"),
                "mode": payload.get("mode"),
                "route_state": payload.get("route_state"),
            }
            report = verify_route_result(
                graph, variant,
                road_conditions=context.get("_route_conditions_snapshot"),
                expected_start_node=ordered_nodes[0],
                expected_end_node=ordered_nodes[-1],
                enforce_budgets=True,
                duration_context_available=duration_context_available,
                weather_info=weather_info,
                task_revision=context.get("task_revision"),
            )
            if report["status"] != "pass":
                return {
                    "error": ("route_verification_unknown" if report["status"] == "unknown"
                              else "route_verification_failed"),
                    "message": _verification_failure_message(
                        report, "一条多目标路线候选与当前路网、事件或约束无法核对，取消本次比较。",
                    ),
                    "route_verification": {**report, "path": f"pareto_{index}"},
                }
            verified_alternatives.append({
                "distance_m": round(float(alternative["distance_m"]), 1),
                "duration_min": round(float(alternative["duration_min"]), 1),
                "slope_step_burden_m": round(float(alternative["slope_step_burden_m"]), 1),
                "scenery_deficit_m": round(float(alternative["scenery_deficit_m"]), 1),
                "greenery_deficit_m": (
                    round(float(alternative["greenery_deficit_m"]), 1)
                    if alternative.get("greenery_deficit_m") is not None else None
                ),
                "greenery_level_avg": alternative.get("greenery_level_avg"),
                "greenery_ndvi_avg": alternative.get("greenery_ndvi_avg"),
                "greenery_coverage": alternative.get("greenery_coverage"),
                "unknown_annotation_m": round(float(alternative["unknown_annotation_m"]), 1),
                "outside_road_m": round(float(alternative["outside_road_m"]), 1),
                "field_truth_verified": False,
            })
        pareto_public = {
            "status": "complete",
            "algorithm": "exact_multiobjective_label_setting",
            "objective_names": pareto.get("objective_names", []),
            "frontier_size": int(pareto.get("frontier_size", len(verified_alternatives))),
            "representative_count": len(verified_alternatives),
            "labels_generated": int(pareto.get("labels_generated", 0)),
            "alternatives": verified_alternatives,
            "scope": "same_graph_condition_weather_snapshot_and_hard_constraints",
            "field_truth_verified": False,
        }
        reports["pareto_frontier"] = {
            "status": "pass", "candidate_count": len(verified_alternatives),
        }
        payload["pareto_frontier"] = pareto_public
    elif kind == "direct" and isinstance(pareto, dict):
        pareto_public = {
            "status": "incomplete",
            "reason": str(pareto.get("reason") or "多目标搜索未完成，未报告完整前沿。"),
            "objective_names": pareto.get("objective_names", []),
            "labels_generated": int(pareto.get("labels_generated", 0)),
            "field_truth_verified": False,
        }
        reports["pareto_frontier"] = {
            "status": "incomplete", "candidate_count": 0,
        }
        payload["pareto_frontier"] = pareto_public

    payload["route_verification"] = {
        "status": "pass", "scope": "internal_graph_and_event_snapshot",
        "data_version_scope": "graph_and_local_file_content", "field_truth_verified": False,
        "event_version": reports["recommended"].get("event_version"),
        "task_revision": context.get("task_revision"),
        "checks": {
            "recommended_route": {"status": reports["recommended"]["status"], "issues": []},
            "shortest_reference": {"status": reports["shortest"]["status"], "issues": []},
            "display_geometry": {"status": "pass", "issues": []},
            **({"pareto_frontier": reports["pareto_frontier"]}
               if "pareto_frontier" in reports else {}),
        },
        "violations": [], "unknowns": [],
        "paths": reports,
    }
    return None


def _audit_segment_geometry(graph, segments):
    for index, segment in enumerate(segments, start=1):
        route = segment["route"]
        geometry = verify_display_geometry(
            graph, route.get("recommended_edge_ids"), route.get("recommended"),
        )
        if geometry["status"] != "pass":
            return {
                "status": geometry["status"],
                "issues": [f"leg_{index}:{issue}" for issue in geometry["issues"]],
                "field_truth_verified": False,
            }
    return None


def _audit_tool_tour(graph, payload, context, planned, poi_nodes, start_node, mode):
    def fail(issue):
        return {"error": "route_verification_failed",
                "message": "游览路线的景点顺序或实际道路无法核对，本次不展示路线。",
                "route_verification": {"status": "fail", "issues": [issue],
                                       "field_truth_verified": False}}

    node_by_identity = {}
    for poi, node in poi_nodes:
        identity = ("id", str(poi["id"])) if poi.get("id") else ("name", poi.get("name"))
        if identity in node_by_identity and node_by_identity[identity] != node:
            return fail("ambiguous_stop_identity")
        node_by_identity[identity] = node
    ordered_nodes = [start_node] if start_node is not None else []
    for poi in planned.get("ordered_pois") or []:
        identity = ("id", str(poi["id"])) if poi.get("id") else ("name", poi.get("name"))
        if identity not in node_by_identity:
            return fail("unknown_ordered_stop")
        ordered_nodes.append(node_by_identity[identity])
    if ordered_nodes != planned.get("ordered_nodes") or len(ordered_nodes) < 2:
        return fail("ordered_stop_mismatch")
    sequence = ordered_nodes + ([ordered_nodes[0]] if planned.get("loop") else [])
    legs = (payload.get("tour") or {}).get("legs")
    if not isinstance(legs, list) or len(legs) != len(sequence) - 1:
        return fail("leg_count_mismatch")
    if (payload.get("tour") or {}).get("total_length_m") != payload.get("recommended_length_m"):
        return fail("tour_length_mismatch")
    segments = [
        {"route": leg, "start_node": sequence[index],
         "end_node": sequence[index + 1], "mode": mode}
        for index, leg in enumerate(legs)
    ]
    report = verify_segmented_route_result(
        graph, payload, road_conditions=context.get("_route_conditions_snapshot"),
        expected_kind="tour", segments=segments,
        duration_context_available=_duration_snapshot(context)[0],
        weather_info=_duration_snapshot(context)[1],
        task_revision=context.get("task_revision"),
    )
    if report["status"] != "pass":
        return {"error": "route_verification_unknown" if report["status"] == "unknown"
                else "route_verification_failed",
                "message": _verification_failure_message(
                    report, "游览路线的景点顺序或实际道路无法核对，本次不展示路线。",
                ),
                "route_verification": report}
    geometry_error = _audit_segment_geometry(graph, segments)
    if geometry_error:
        _merge_display_geometry_check(report, geometry_error)
        return {"error": "route_verification_unknown" if geometry_error["status"] == "unknown"
                else "route_verification_failed",
                "message": "游览路线画线与实际选用道路不一致，本次不展示路线。",
                "route_verification": report}
    _merge_display_geometry_check(report)
    payload["route_verification"] = report
    return None


def _unverified_transfer_gap_m(graph, first_end_node, second_start_node):
    if first_end_node == second_start_node:
        return 0.0
    try:
        first_lon, first_lat = get_node_coords(graph, first_end_node)
        second_lon, second_lat = get_node_coords(graph, second_start_node)
        return _haversine(first_lat, first_lon, second_lat, second_lon)
    except (KeyError, TypeError, ValueError):
        return float("inf")


def _query_scene_evidence(args: dict, ctx: dict | None):
    keyword = args.get("scene_query_keyword") if isinstance(args, dict) else None
    if keyword is None:
        return None, None
    if not isinstance(keyword, str) or not keyword.strip() or len(keyword.strip()) > 120:
        return {"error": "invalid_scene_query_keyword",
                "message": "道路线索查询需要 1 到 120 个字的明确道路或地点关键词。"}, None
    keyword = keyword.strip()
    context = ctx if isinstance(ctx, dict) else {}
    cached = context.get("_route_scene_evidence_query")
    if isinstance(cached, dict) and cached.get("keyword") == keyword:
        return None, cached
    result, _ = _tool_query_road_clues({"keyword": keyword, "limit": 20}, ctx)
    if not isinstance(result, dict) or result.get("error"):
        return (result if isinstance(result, dict) else {
            "error": "road_clues_unavailable",
            "message": "道路线索暂时无法确认。",
        }), None
    clues = result.get("clues") or []
    adopted = [clue for clue in clues if clue.get("status") == "adopted"]
    pending = [clue for clue in clues if clue.get("status") in {"pending", "reviewing"}]
    evidence = {
        "keyword": keyword,
        "status": ("adopted_evidence_found" if adopted else
                   "unverified_clues_found" if pending else "no_matching_clues"),
        "clues": clues,
        "adopted_clue_count": len(adopted),
        "unverified_clue_count": len(pending),
        "query_message": result.get("message", ""),
        "route_effect": "仅已采纳且在计划经过时刻有效的事件会影响路线；待复核线索不改变通行状态。",
    }
    if isinstance(ctx, dict):
        ctx["_route_scene_evidence_query"] = evidence
    return None, evidence


def _scene_evidence_clarification(evidence: dict):
    if evidence.get("unverified_clue_count"):
        question = (
            f"“{evidence['keyword']}”目前只有待核实线索，不能按已封路处理。"
            "要先按已核实路况规划，还是等道路情况核实后再规划？"
        )
        options = ["先按已核实路况规划", "等核实后再规划"]
        basis = "unverified_scene_evidence"
    elif evidence.get("status") == "no_matching_clues":
        keyword = evidence["keyword"]
        if evidence.get("public_collection_attempted"):
            question = (
                f"本地线索和一次公开来源检索都没有找到“{keyword}”的已核实记录。"
                "要先按当前已核实路况规划，还是等补充可靠信息后再规划？"
            )
            options = ["先按已核实路况规划", "等补充可靠信息后再规划"]
            basis = "public_scene_evidence_unavailable"
        else:
            return ({
                "decision_status": "evidence_query_needed",
                "message": (
                    f"本地线索库没有找到“{keyword}”的记录。"
                    "如果这是近期道路变化，可先查一次公开来源；仍无可靠结果再向用户澄清。"
                ),
                "scene_evidence_query": evidence,
                "next_action": {
                    "tool": "collect_road_clues",
                    "arguments": {"source": "web", "query": keyword, "place": keyword},
                },
                "decision_policy": {
                    "method": "query_before_clarification",
                    "decision_basis": "no_local_scene_evidence",
                },
            }, None)
    else:
        question = (
            f"目前没有查到“{evidence['keyword']}”的已采纳或待核实线索。"
            "要先按当前已核实路况规划，还是先补充道路信息？"
        )
        options = ["按当前已核实路况规划", "补充道路信息后再规划"]
        basis = "scene_evidence_unavailable"
    return ({
        "decision_status": "clarification_needed",
        "message": question,
        "scene_evidence_query": evidence,
        "decision_policy": {"method": "query_before_clarification", "decision_basis": basis},
    }, {"clarify": {
        "question": question, "options": options,
        "slot": "road_scene_evidence", "decision_basis": basis,
    }})


def _scene_collection_attempted(ctx: dict | None, keyword: str) -> bool:
    if not isinstance(ctx, dict):
        return False
    key = _normalize_clue_place(keyword)
    attempts = ctx.get("_route_scene_collection_attempts") or []
    return bool(key and key in attempts)


def _compute_route_with_condition_snapshot(compute_fn, context: dict, kwargs: dict):
    """Keep the last attempted temporal snapshot available on fail-closed paths."""
    context["_route_conditions_snapshot"] = kwargs.get("road_conditions") or []
    return compute_fn(**kwargs)


def _conditional_prefix_durations(routes_by_label, contexts_by_label):
    """Estimate shared-prefix time using the same directed graph and evidence snapshots."""
    from agents import conditional_execution

    routes = [item["route"] for item in routes_by_label]
    prefix = conditional_execution.common_prefix(routes)
    durations = {}
    for item in routes_by_label:
        label = item["label"]
        route = item["route"]
        context = contexts_by_label[label]
        graph = context.get("_route_graph_snapshot")
        mode = route.get("mode")
        if graph is None or mode not in {"walk", "bike", "drive"}:
            raise conditional_execution.ConditionalPolicyError("缺少条件策略所需的路网或出行方式快照。")
        mode_graph = get_routing_index(graph).for_mode(mode).graph
        weather_snapshot = context.get("_route_weather_snapshot")
        weather_info = (weather_snapshot.get("live")
                        if isinstance(weather_snapshot, dict) else None)
        try:
            penalties = temporal_routing._duration_penalties(
                mode_graph,
                context.get("_route_conditions_snapshot") or [],
                mode,
                weather_info,
            )
            durations[label] = sum(
                temporal_routing._edge_duration_seconds(
                    mode_graph, edge, mode, penalties,
                )
                for edge in prefix
            )
        except Exception as exc:
            raise conditional_execution.ConditionalPolicyError(
                "无法用当前路线与路况快照估算共同路段的时间。"
            ) from exc
    return durations


def _conditional_prefix_distance_m(routes_by_label, contexts_by_label):
    """Measure the shared directed prefix from its frozen graph snapshot."""
    from agents import conditional_execution

    prefix = conditional_execution.common_prefix(
        [item["route"] for item in routes_by_label]
    )
    if not prefix:
        return 0.0
    first = routes_by_label[0]
    context = contexts_by_label[first["label"]]
    graph = context.get("_route_graph_snapshot")
    mode = first["route"].get("mode")
    if graph is None or mode not in {"walk", "bike", "drive"}:
        raise conditional_execution.ConditionalPolicyError(
            "缺少共同路段距离核算所需的路网快照。"
        )
    mode_graph = get_routing_index(graph).for_mode(mode).graph
    total_m = 0.0
    for u, v, key in prefix:
        edge = mode_graph.get_edge_data(u, v, key)
        if not isinstance(edge, dict):
            raise conditional_execution.ConditionalPolicyError(
                "共同路段无法在冻结路网快照中定位。"
            )
        try:
            length_m = float(edge.get("length"))
        except (TypeError, ValueError):
            raise conditional_execution.ConditionalPolicyError(
                "共同路段缺少有效的路网长度。"
            ) from None
        if not math.isfinite(length_m) or length_m <= 0:
            raise conditional_execution.ConditionalPolicyError(
                "共同路段长度无效。"
            )
        total_m += length_m
    return total_m


def _conditional_route_option(route):
    """Return the verified fields needed to render or execute one route branch."""
    fields = (
        "start", "end", "mode", "route_kind", "route_state", "recommended",
        "steps", "duration_min", "distance_m", "recommended_length_m",
        "shortest", "shortest_length_m", "shortest_baseline_feasible",
        "strategy", "explanation", "via", "legs", "route_events",
        "endpoint_access",
    )
    if not isinstance(route, dict) or not isinstance(route.get("route_state"), dict):
        raise ValueError("条件路线缺少可执行的已核验路线状态。")
    return {key: deepcopy(route[key]) for key in fields if key in route}


def _tool_plan_route_scenarios(args: dict, ctx: dict | None):
    """Counterfactually plan plausible readings, then commit only an invariant route."""
    execution_settings = args.get("execution_policy")
    execution_deadline = None
    if execution_settings is not None:
        if not isinstance(execution_settings, dict):
            return {"error": "invalid_execution_policy", "message": "条件执行设置格式无效。"}, None
        deadline_text = execution_settings.get("arrival_deadline")
        if not isinstance(deadline_text, str) or not deadline_text.strip():
            return {"error": "invalid_execution_policy", "message": "条件执行需要用户确认的绝对到达截止时间。"}, None
        try:
            planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                            if isinstance(ctx, dict) else None) or time.time()
            execution_deadline = temporal_routing.parse_departure_time(
                deadline_text, now=planning_now,
            )
        except (ValueError, TypeError) as exc:
            return {"error": "invalid_execution_policy", "message": str(exc)}, None

    scene_error, scene_evidence = _query_scene_evidence(args, ctx)
    if scene_error:
        return scene_error, None
    scenario_args = args
    generated_scene_policy = None
    selected_scene_ids = (
        execution_settings.get("scene_clue_ids")
        if isinstance(execution_settings, dict) else None
    )
    has_unverified_scene = bool(
        scene_evidence and (
            scene_evidence.get("status") != "adopted_evidence_found"
            or scene_evidence.get("unverified_clue_count")
        )
    )
    if has_unverified_scene and selected_scene_ids:
        if args.get("decision_scenarios") is not None:
            return {
                "error": "scene_clue_scenarios_conflict",
                "message": "带待核实线索生成条件路线时，路线分支由服务端根据原始候选道路生成。",
            }, None
        if (not isinstance(selected_scene_ids, list) or not selected_scene_ids
                or len(selected_scene_ids) > 5
                or any(not isinstance(item, str) or not item for item in selected_scene_ids)
                or len(set(selected_scene_ids)) != len(selected_scene_ids)):
            return {
                "error": "invalid_scene_clue_ids",
                "message": "条件路线需要一至五个不重复的待核实线索编号。",
            }, None
        pending_ids = {
            item.get("clue_id") for item in (scene_evidence.get("clues") or [])
            if isinstance(item, dict) and item.get("status") in {"pending", "reviewing"}
        }
        if not set(selected_scene_ids) <= pending_ids:
            return {
                "error": "scene_clue_not_in_query",
                "message": "条件路线只能使用本次道路查询返回的待核实线索。",
            }, None
        try:
            from agents.scene_execution import (
                SceneExecutionInputError, build_pending_clue_scenarios,
            )
            from spatial import road_clues

            clues = [road_clues.get_clue(clue_id) for clue_id in selected_scene_ids]
            if any(clue is None for clue in clues):
                raise SceneExecutionInputError("待核实线索已不存在，请重新查询。")
            mode = args.get("mode") or "walk"
            graph = ((ctx or {}).get("_route_graph_snapshot")
                     if isinstance(ctx, dict) else None) or _ensure_graph()
            if graph is None:
                raise SceneExecutionInputError("校园路网暂时不可用，无法生成条件路线。")
            mode_graph = get_routing_index(graph).for_mode(mode).graph
            generated_scene_policy = build_pending_clue_scenarios(
                args, clues, route_graph=mode_graph, mode=mode,
                now_epoch=planning_now, deadline_epoch=execution_deadline,
            )
        except (ValueError, TypeError) as exc:
            return {
                "decision_status": "conditional_policy_not_certified",
                "message": str(exc),
                "scene_evidence_query": scene_evidence,
                "decision_policy": {
                    "method": "pending_scene_evidence_conditional_route",
                    "decision_basis": "scene_evidence_not_safely_mappable",
                },
            }, None
        except Exception as exc:
            logger.exception("读取待核实线索或解析候选道路失败")
            return {
                "error": "scene_evidence_unavailable",
                "message": "待核实线索或候选道路暂时无法读取，未生成条件路线。",
                "failure_type": type(exc).__name__,
            }, None

        scenario_args = deepcopy(args)
        scenario_args["decision_question"] = generated_scene_policy["decision_question"]
        scenario_args["decision_scenarios"] = generated_scene_policy["decision_scenarios"]
        scene_evidence["conditional_execution"] = {
            key: generated_scene_policy[key]
            for key in (
                "source_clue_ids", "source_labels", "road_name",
                "candidate_edge_ids", "evidence_status", "route_effect",
            )
        }
    elif selected_scene_ids:
        return {
            "error": "scene_clue_not_unverified",
            "message": "本次查询没有待核实线索可用于生成条件路线，请按已核实路况规划。",
        }, None
    elif has_unverified_scene:
        scene_evidence["public_collection_attempted"] = _scene_collection_attempted(
            ctx, scene_evidence["keyword"],
        )
        return _scene_evidence_clarification(scene_evidence)

    try:
        question, prepared = counterfactual_planner.prepare_scenarios(scenario_args)
    except counterfactual_planner.ScenarioInputError as exc:
        return {"error": exc.code, "message": str(exc)}, None
    if execution_settings is not None:
        from agents import conditional_execution
        try:
            conditional_execution.validate_scenario_contract(
                scenario_args, prepared, execution_settings.get("fallback_label"),
            )
        except (ValueError, TypeError) as exc:
            return {"error": "invalid_execution_policy", "message": str(exc)}, None

    scenario_modes = {scenario.get("mode", "walk") for _label, _outcome, scenario in prepared}
    planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                    if isinstance(ctx, dict) else None) or time.time()
    try:
        scenario_departures = [temporal_routing.parse_departure_time(
            scenario.get("departure_time"), now=planning_now,
        ) for _label, _outcome, scenario in prepared]
    except ValueError as exc:
        return {"error": "invalid_departure_time", "message": str(exc)}, None
    if execution_settings is not None and (
            any(not math.isclose(value, scenario_departures[0], abs_tol=1.0)
                for value in scenario_departures)
            or scenario_departures[0] < planning_now - 60
            or scenario_departures[0] > planning_now + 60):
        return {
            "error": "invalid_execution_policy",
            "message": "条件执行首版只支持从当前时刻出发，所有情景必须使用同一出发时刻。",
        }, None
    if any(epoch < planning_now - 60 for epoch in scenario_departures):
        return {
            "error": "past_departure_not_supported",
            "message": "当前路网和天气/交通快照不支持回溯规划过去时刻的路线。",
        }, None
    future_departure = any(epoch > planning_now + 60 for epoch in scenario_departures)
    if isinstance(ctx, dict):
        ctx["_route_plan_now_epoch"] = planning_now
    context, snapshot_error = _prepare_route_context(
        ctx, route_modes=None if future_departure else scenario_modes,
        include_event_history=True,
        load_current_weather=not future_departure,
    )
    if snapshot_error:
        return snapshot_error, None
    if future_departure:
        context["_route_conditions_snapshot"] = [
            condition for condition in context["_route_conditions_snapshot"]
            if not (isinstance(condition, dict)
                    and isinstance(condition.get("source"), dict)
                    and condition["source"].get("kind") == "amap_live_traffic")
        ]
        context["_route_weather_snapshot"] = {"live": None}
        context["_route_live_traffic_loaded"] = True
        context.pop("_route_live_traffic_summary", None)
        context["_route_condition_version_snapshot"] = list(
            context.get("_route_event_history_snapshot") or []
        )
        if "drive" in scenario_modes:
            context["_route_live_traffic_summary"] = {
                "status": "not_applied_future_departure",
                "source_label": "高德实时交通态势",
                "coverage_note": "当前交通态势不是未来预测，未用于未来出发路线。",
            }
    if scene_evidence:
        context["_route_scene_evidence_query"] = scene_evidence

    evaluated = []
    scenario_contexts = {}
    for label, _outcome, scenario_args in prepared:
        scenario_context = dict(context)
        # A counterfactual branch must neither consume nor issue a user's route proof.
        for key in ("_reuse_route_state", "_reuse_expected_state", "_route_proof_identity"):
            scenario_context.pop(key, None)
        result, artifact = _tool_plan_route(scenario_args, scenario_context)
        route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
        if not isinstance(result, dict):
            return {"error": "decision_scenario_evaluation_failed",
                    "message": "有一种路线解释未能完成核验，本轮没有提交路线。"}, None
        evaluated.append({"label": label, "result": result,
                          "route": route if isinstance(route, dict) else None})
        scenario_contexts[label] = scenario_context

    if execution_settings is not None:
        from agents import conditional_execution

        try:
            prefix_durations = _conditional_prefix_durations(evaluated, scenario_contexts)
            prefix_distance_m = _conditional_prefix_distance_m(
                evaluated, scenario_contexts,
            )
            policy = conditional_execution.synthesize_policy(
                question=question,
                prepared=prepared,
                evaluated=evaluated,
                fallback_label=execution_settings["fallback_label"],
                departure_epoch=scenario_departures[0],
                deadline_epoch=execution_deadline,
                prefix_duration_s=prefix_durations,
                prefix_distance_m=prefix_distance_m,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "error": "conditional_policy_not_certified",
                "decision_status": "conditional_policy_not_certified",
                "message": str(exc),
            }, None
        if generated_scene_policy:
            policy["evidence_basis"] = {
                "status": generated_scene_policy["evidence_status"],
                "clue_ids": generated_scene_policy["source_clue_ids"],
                "source_labels": generated_scene_policy["source_labels"],
                "road_name": generated_scene_policy["road_name"],
                "candidate_edge_ids": generated_scene_policy["candidate_edge_ids"],
                "automatic_route_effect": False,
            }
        if policy.get("status") != "ready":
            return {
                "decision_status": "conditional_policy_not_certified",
                "message": policy.get("message") or "保底路线未通过截止时间核验，未提交条件策略。",
                "conditional_execution_policy": policy,
                "scenario_results": [
                    counterfactual_planner._route_summary(
                        item["label"], item["result"], item["route"],
                    )
                    for item in evaluated
                ],
            }, None
        fallback_route = deepcopy(next(
            item["route"] for item in evaluated
            if item["label"] == execution_settings["fallback_label"]
        ))
        policy["route_options"] = {
            item["label"]: _conditional_route_option(item["route"])
            for item in evaluated
        }
        fallback_route["decision_status"] = "conditional_policy_ready"
        fallback_route["conditional_execution_policy"] = policy
        fallback_route["scenario_results"] = [
            counterfactual_planner._route_summary(
                item["label"], item["result"], item["route"],
            )
            for item in evaluated
        ]
        if scene_evidence:
            fallback_route["scene_evidence_query"] = scene_evidence
        return fallback_route, {
            "route": fallback_route,
            "route_kind": "direct",
            "conditional_execution_policy": policy,
        }

    result, artifact = counterfactual_planner.decide_route(question, evaluated)
    if scene_evidence and isinstance(result, dict):
        result["scene_evidence_query"] = scene_evidence
    return result, artifact


def _tool_plan_route(args, ctx):
    if (isinstance(args, dict) and (
            args.get("decision_scenarios") is not None
            or args.get("execution_policy") is not None
    )):
        return _tool_plan_route_scenarios(args, ctx)
    scene_error, scene_evidence = _query_scene_evidence(args, ctx)
    if scene_error:
        return scene_error, None
    if scene_evidence and (scene_evidence.get("status") != "adopted_evidence_found"
                          or scene_evidence.get("unverified_clue_count")):
        scene_evidence["public_collection_attempted"] = _scene_collection_attempted(
            ctx, scene_evidence["keyword"],
        )
        return _scene_evidence_clarification(scene_evidence)
    planning_now = ((ctx or {}).get("_route_plan_now_epoch")
                    if isinstance(ctx, dict) else None) or time.time()
    try:
        departure_epoch = temporal_routing.parse_departure_time(
            args.get("departure_time"), now=planning_now,
        )
    except ValueError as exc:
        return {"error": "invalid_departure_time", "message": str(exc)}, None
    if departure_epoch < planning_now - 60:
        return {
            "error": "past_departure_not_supported",
            "message": "当前路网和天气/交通快照不支持回溯规划过去时刻的路线。",
        }, None
    future_departure = departure_epoch > planning_now + 60
    if isinstance(ctx, dict):
        ctx["_route_plan_now_epoch"] = planning_now
    graph_started = time.perf_counter()
    context, snapshot_error = _prepare_route_context(
        ctx,
        route_modes=None if future_departure else args.get("mode") or "walk",
        include_event_history=True,
        load_current_weather=not future_departure,
    )
    if snapshot_error:
        return snapshot_error, None
    if future_departure:
        context["_route_conditions_snapshot"] = [
            condition for condition in context["_route_conditions_snapshot"]
            if not (isinstance(condition, dict)
                    and isinstance(condition.get("source"), dict)
                    and condition["source"].get("kind") == "amap_live_traffic")
        ]
        context["_route_weather_snapshot"] = {"live": None}
        context["_route_live_traffic_loaded"] = True
        context.pop("_route_live_traffic_summary", None)
        context["_route_condition_version_snapshot"] = list(
            context.get("_route_event_history_snapshot") or []
        )
        if args.get("mode", "walk") == "drive":
            context["_route_live_traffic_summary"] = {
                "status": "not_applied_future_departure",
                "source_label": "高德实时交通态势",
                "coverage_note": "当前交通态势不是未来预测，未用于未来出发路线。",
            }
        if isinstance(ctx, dict):
            ctx["_route_conditions_snapshot"] = context["_route_conditions_snapshot"]
            ctx["_route_weather_snapshot"] = context["_route_weather_snapshot"]
            ctx["_route_live_traffic_loaded"] = True
            ctx["_route_condition_version_snapshot"] = context["_route_condition_version_snapshot"]
            if context.get("_route_live_traffic_summary"):
                ctx["_route_live_traffic_summary"] = context["_route_live_traffic_summary"]
            else:
                ctx.pop("_route_live_traffic_summary", None)
    G, G_mode, mode, weather_info = _plan_common(args, context)
    common_graph_ms = (time.perf_counter() - graph_started) * 1000
    poi_started = time.perf_counter()
    start_node, start_name, err = _resolve_endpoint(args.get("start"), G_mode)
    if err:
        return err, None
    end_node, end_name, err = _resolve_endpoint(args.get("end"), G_mode)
    if err:
        return err, None
    if start_node == end_node:
        return {"error": "same_poi", "message": "起点和终点相同（或距离太近），换个目的地试试"}, None

    end_poi, _ = find_poi_ambiguous((args.get("end") or {}).get("name", ""))
    poi_resolution_ms = (time.perf_counter() - poi_started) * 1000
    decision = _strategy_for_args(args, ctx, end_poi=end_poi)

    temporal_events = [
        event for event in context.get("_route_event_history_snapshot") or []
        if temporal_routing.is_time_window_event(event)
        and not event.get("revoked_at")
        and (not event.get("end_time")
             or float(event.get("end_time") or 0) > departure_epoch)
    ]
    reuse_assessment = None
    reuse_state = context.get("_reuse_route_state")
    expected_reuse_state = context.get("_reuse_expected_state")
    if isinstance(reuse_state, dict) and not temporal_events:
        call_matches_state = (
            reuse_state.get("route_kind") == "direct"
            and reuse_state.get("start") == args.get("start")
            and reuse_state.get("end") == args.get("end")
            and reuse_state.get("travel_mode") == mode
            and reuse_state.get("hard_constraints") == (args.get("constraints") or {})
            and reuse_state.get("strategy", {}).get("name") == decision.name
            and expected_reuse_state is not None
        )
        reuse_assessment = (
            route_reuse_module.assess_shortest_path_reuse(
                reuse_state,
                G,
                context["_route_conditions_snapshot"],
                expected_state=expected_reuse_state,
                proof_identity=context.get("_route_proof_identity"),
            )
            if call_matches_state else {
                "reuse_path": False, "reason": "route_call_mismatch", "edge_ids": None,
            }
        )

    base_conditions = [
        condition for condition in context["_route_conditions_snapshot"]
        if not temporal_routing.is_time_window_event(condition)
    ]
    route_kwargs = {
        "G": G, "start_node": start_node, "end_node": end_node,
        "constraints": args.get("constraints") or {},
        "weights": decision.weights, "mode": mode, "weather_info": weather_info,
        "strategy_name": decision.name, "detour_cap": decision.detour_cap,
        "include_pareto_frontier": args.get("include_pareto_frontier") is True,
        "frontier_detour_cap": args.get("frontier_detour_cap"),
        "use_pareto_decision": args.get("_skip_pareto") is not True,
        "reuse_exact_shortest_edges": (
            reuse_assessment.get("edge_ids")
            if reuse_assessment and reuse_assessment.get("reuse_path") else None
        ),
    }
    try:
        result, effective_conditions, temporal_policy = (
            temporal_routing.compute_route_with_temporal_conditions(
                lambda **kwargs: _compute_route_with_condition_snapshot(
                    compute_route, context, kwargs,
                ),
                graph=G, mode=mode, departure_epoch=departure_epoch,
                base_conditions=base_conditions,
                scheduled_conditions=context.get("_route_event_history_snapshot") or [],
                weather_info=weather_info, route_kwargs=route_kwargs,
            )
        )
        context["_route_conditions_snapshot"] = effective_conditions
        temporal_policy["road_event_snapshot_version"] = current_road_condition_version(
            context.get("_route_condition_version_snapshot") or effective_conditions
        )
        context["_route_temporal_policy"] = temporal_policy
        context["_route_temporal_active"] = bool(
            temporal_policy.get("applied_edge_event_count")
        )
    except temporal_routing.TemporalRouteError as e:
        return {"error": "temporal_route_unresolved", "message": str(e)}, None
    except BudgetSearchIncomplete as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    except RouteNoPathError as e:
        overview, applied = active_condition_overview(G_mode, context["_route_conditions_snapshot"], mode)
        response = {
            "error": "route_not_found", "reason_code": "graph_no_path",
            "message": str(e),
            "road_condition_overview": overview,
            "road_conditions_applied": applied,
            "route_request": {
                "start": {**(args.get("start") or {}), "name": start_name},
                "end": {**(args.get("end") or {}), "name": end_name},
                "travel_mode": mode,
                "strategy": {"name": decision.name},
                "hard_constraints": args.get("constraints") or {},
                "data_version": _data_version_for_graph(G),
                "road_condition_version": current_road_condition_version(
                    context["_route_conditions_snapshot"]
                ),
            },
        }
        # Exact OD evidence is recorded only for isolated synthetic replay.
        if (os.getenv("AGENT_REPLAY_ENABLE_LOCAL") == "1"
                and os.getenv("AGENT_TOOL_TRACE_ENABLED") == "1"
                and os.getenv("FLASK_ENV", "development") != "production"):
            constraints = args.get("constraints") or {}
            avoid_steps = constraints.get("avoid_steps", False)
            if isinstance(avoid_steps, bool):
                request = {"start_node": int(start_node), "end_node": int(end_node),
                           "mode": mode, "avoid_steps": avoid_steps}
                encoded = json.dumps(request, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")
                response["request_digest"] = hashlib.sha256(encoded).hexdigest()
        return response, None
    except ValueError as e:
        return {"error": "route_not_found", "message": str(e)}, None

    payload = _route_payload(G, result, start_name, end_name, mode)
    from agents.result_maintenance import weather_input_fingerprint
    payload["weather_input_sha256"] = weather_input_fingerprint(weather_info)
    payload["timings_ms"]["graph_prepare"] = round(
        payload["timings_ms"]["graph_prepare"] + common_graph_ms, 3
    )
    payload["timings_ms"]["poi_resolution"] = round(poi_resolution_ms, 3)
    payload["timings_ms"] = normalize_timings(payload["timings_ms"])
    payload["strategy"] = decision.as_dict()
    if scene_evidence:
        payload["scene_evidence_query"] = scene_evidence
    payload["endpoint_access"] = {
        "start": _endpoint_access_evidence(args.get("start"), start_node, G_mode, mode),
        "end": _endpoint_access_evidence(args.get("end"), end_node, G_mode, mode),
        "max_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
    }
    _attach_route_state(
        payload, "direct", args, context, G, decision,
        args["start"], args["end"], travel_mode=mode,
    )
    verification_error = _audit_tool_route(
        G, payload, context, [start_node, end_node], "direct",
    )
    if verification_error:
        return verification_error, None
    # The verification above checks the exact projected conditions used for
    # this route.  The public state must instead track the published event
    # registry so later event polling and replan compare like with like.
    registry_version = context["_route_registry_version"]
    payload["route_state"]["road_condition_version"] = registry_version
    payload["evidence"]["road_condition_version"] = registry_version
    payload["route_verification"]["event_registry_version"] = registry_version
    payload["route_events"], _, payload["road_condition_overview"] = route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    departure_conditions = temporal_routing.conditions_active_at(
        context.get("_route_event_history_snapshot") or [], departure_epoch,
    )
    departure_conditions.extend(
        condition for condition in base_conditions
        if isinstance(condition, dict)
        and isinstance(condition.get("source"), dict)
        and condition["source"].get("kind") == "amap_live_traffic"
    )
    departure_overview, _ = active_condition_overview(
        G_mode, departure_conditions, mode,
    )
    overview_by_id = {
        str(item.get("id")): item
        for item in [*departure_overview, *payload["road_condition_overview"]]
        if item.get("id") is not None
    }
    payload["road_condition_overview"] = list(overview_by_id.values())
    temporal_policy["event_overview_scope"] = "计划出发时有效事件与实际路线时间窗约束的并集"
    _annotate_live_traffic_route_effects(payload)
    if reuse_assessment is not None:
        payload["execution_optimization"] = {
            "method": ("certified_exact_shortest_path_reuse"
                       if reuse_assessment.get("reuse_path") else "full_shortest_search"),
            "path_reused": bool(reuse_assessment.get("reuse_path")),
            "reason": reuse_assessment.get("reason"),
            "edge_change_set": reuse_assessment.get("change_set"),
            "event_change_set": reuse_assessment.get("event_change_set"),
            "dijkstra_runs": result.get("dijkstra_runs"),
            "reverified": True,
        }
    if isinstance(payload.get("route_state"), dict):
        if (not context.get("_route_temporal_active")
                and current_road_condition_version(context["_route_conditions_snapshot"])
                == registry_version):
            proof_identity = context.get("_route_proof_identity")
            if reuse_assessment and reuse_assessment.get("reuse_path"):
                proof_identity = reuse_assessment["proof_identity"]
            elif isinstance(reuse_state, dict) and (reuse_state.get("reuse_certificate") or {}).get("task_id"):
                # A rejected task handle must not silently become an unbound proof.
                proof_identity = None
            payload["route_state"] = route_reuse_module.issue_shortest_path_reuse_certificate(
                payload["route_state"], payload, G,
                context["_route_conditions_snapshot"], verified=True,
                proof_identity=proof_identity,
            )
    payload["temporal_routing"] = temporal_policy
    return payload, {"route": payload}


def _tool_plan_via_route(args, ctx):
    context, snapshot_error = _prepare_route_context(
        ctx, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None
    G, G_mode, mode, weather_info = _plan_common(args, context)
    start_node, start_name, err = _resolve_endpoint(args.get("start"), G_mode)
    if err:
        return err, None
    end_node, end_name, err = _resolve_endpoint(args.get("end"), G_mode)
    if err:
        return err, None

    requested_points = args.get("via_points")
    via_name = (args.get("via_name") or "").strip()
    via_sub = (args.get("via_subcategory") or "").strip()
    via_activity = (args.get("via_activity") or "").strip()
    if not via_activity and via_sub in ACTIVITY_LABELS:
        via_activity, via_sub = via_sub, ""
    via_coord = args.get("via_coord")
    has_single_via = bool(via_name or via_sub or via_activity or via_coord)
    if requested_points is not None and has_single_via:
        return {"error": "conflicting_via_arguments",
                "message": "多个途经点 via_points 不能与单个途经点参数同时使用"}, None
    if requested_points is not None:
        if (not isinstance(requested_points, list) or not requested_points
                or len(requested_points) > _MAX_VIA_POINTS):
            return {"error": "invalid_via_points",
                    "message": f"途经点需按顺序提供 1 到 {_MAX_VIA_POINTS} 个地点或坐标"}, None
    elif not has_single_via:
        return {"error": "missing_via", "message": "缺少途经点：请用 via_name、via_subcategory、via_activity 或 via_coord 指定"}, None

    via_entries = []
    detour_ratio = None
    if requested_points is not None:
        for idx, ref in enumerate(requested_points, start=1):
            if not isinstance(ref, dict):
                return {"error": "invalid_via_points",
                        "message": f"第 {idx} 个途经点格式无效，请提供地点名或坐标"}, None
            if ref.get("type") == "coord":
                coords = ref.get("coordinates") or ref
                try:
                    lng, lat = float(coords.get("lng")), float(coords.get("lat"))
                except (AttributeError, TypeError, ValueError):
                    return {"error": "via_coord_invalid",
                            "message": f"第 {idx} 个途经点缺少有效的 WGS-84 坐标"}, None
                if not (math.isfinite(lng) and math.isfinite(lat)
                        and -180 <= lng <= 180 and -90 <= lat <= 90):
                    return {"error": "via_coord_invalid",
                            "message": f"第 {idx} 个途经点坐标超出有效范围"}, None
                ref = {**ref, "coordinates": {"lng": lng, "lat": lat}}
            node, display, err = _resolve_endpoint(ref, G_mode)
            if err:
                return {**err, "message": f"第 {idx} 个途经点无法解析：{err.get('message', '地点无效')}"}, None
            via_info = {"name": display}
            normalized_ref = {"name": display, "type": "poi"}
            if isinstance(ref, dict) and ref.get("type") == "coord":
                coords = ref.get("coordinates") or ref
                normalized_coords = {"lng": float(coords["lng"]), "lat": float(coords["lat"])}
                via_info["coordinates"] = normalized_coords
                normalized_ref = {"name": display, "type": "coord",
                                  "coordinates": normalized_coords}
            else:
                poi = (next((item for item in load_pois() if item.get("id") == ref.get("poi_id")), None)
                       if ref.get("poi_id") else find_poi_ambiguous(display)[0])
                if poi:
                    via_info = _poi_public(poi)
                if ref.get("poi_id"):
                    normalized_ref["poi_id"] = ref["poi_id"]
            access_evidence = _endpoint_access_evidence(ref, node, G_mode, mode)
            via_entries.append({"node": node, "name": display, "info": via_info,
                                "ref": normalized_ref, "access": access_evidence})
    elif via_coord:
        # 坐标途经点：直接吸附到最近路网节点
        try:
            via_lng = float(via_coord.get("lng"))
            via_lat = float(via_coord.get("lat"))
            via_display = "地图途经点"
            via_node, via_access, error = _snap_wgs_to_network(
                via_lng, via_lat, G_mode, via_display,
            )
            if error:
                return error, None
            via_info = {"name": via_display}
            via_entries = [{"node": via_node, "name": via_display, "info": via_info,
                            "ref": {"name": via_display, "type": "coord",
                                    "coordinates": {"lng": via_lng, "lat": via_lat}},
                            "access": via_access}]
            detour_ratio = None
        except (TypeError, ValueError, RuntimeError) as e:
            return {"error": "via_coord_invalid", "message": f"途经点坐标无效: {e}"}, None
    elif via_name:
        via_node, via_display, err = _resolve_endpoint({"name": via_name}, G_mode)
        if err:
            return err, None
        via_poi, _ = find_poi_ambiguous(via_name)
        via_info = _poi_public(via_poi) if via_poi else {"name": via_display}
        via_access = _endpoint_access_evidence(
            {"name": via_display, "type": "poi"}, via_node, G_mode, mode,
        )
        via_entries = [{"node": via_node, "name": via_display, "info": via_info,
                        "ref": {"name": via_display, "type": "poi"}, "access": via_access}]
        detour_ratio = None
    else:
        # 类别途经：检索候选 → 顺路性排序 → 取最顺路的
        via_activities = [via_activity] if via_activity else None
        via_categories = (list(ACTIVITY_SUBCATEGORIES.get(via_activity, ()))
                          if via_activity else [via_sub])
        via_type = "sports" if via_activity in {
            "basketball", "badminton", "table_tennis", "football", "volleyball",
            "tennis", "running", "fitness", "swimming",
        } else None
        cands = _search_poi_categories(
            via_categories, via_type, "", None, True, activities=via_activities,
        )
        if not cands:
            return {"error": "no_via_candidates",
                    "message": f"校园主数据中没有找到「{ACTIVITY_LABELS.get(via_activity, via_sub)}」途经地点"}, None
        # Candidate snapping and detour ranking must see the same closures and
        # hard constraints as the route computed below. The raw graph could
        # otherwise nominate a closed or steps-only shortcut.
        constraints = args.get("constraints") or {}
        if not isinstance(constraints, dict):
            return {"error": "invalid_constraints", "message": "通行约束格式不正确"}, None
        try:
            via_graph, _, _, _ = apply_conditions_to_graph(
                G_mode, context["_route_conditions_snapshot"], mode, strict=True,
            )
        except RoadConditionsUnavailableError:
            logger.exception("路况事件无法匹配当前路网，拒绝选择途经地点")
            return {"error": "road_conditions_unavailable",
                    "message": "当前管制信息无法与路网对应，途经地点暂不可核实。"}, None
        from spatial.routing import _filter_by_constraints
        via_graph, _, _ = _filter_by_constraints(via_graph, constraints)
        poi_nodes = []
        for p in cands:
            try:
                lng_wgs, lat_wgs = gcj02_to_wgs84(p["lon"], p["lat"])
                node, access, snap_error = _snap_wgs_to_network(
                    lng_wgs, lat_wgs, via_graph, p.get("name", "途经地点"),
                )
                if not snap_error:
                    enriched = dict(p)
                    enriched["_endpoint_access"] = access
                    poi_nodes.append((enriched, node))
            except Exception:
                continue
        on_the_way, off_the_way = rank_via_candidates(
            via_graph, start_node, end_node, poi_nodes, mode=mode,
        )
        if not on_the_way:
            return {
                "error": "no_on_the_way_via",
                "message": "顺路范围内没有合适的途经点（绕行比都超过 1.5），"
                           "可以放弃途经直接规划，或让用户在以下相对近的候选中选择",
                "off_the_way": [{"poi": _poi_public(p), "detour_ratio": r,
                                 "endpoint_access": p.get("_endpoint_access")}
                                for p, _, r in off_the_way[:3]],
            }, None
        via_poi, via_node, detour_ratio = on_the_way[0]
        via_info = _poi_public(via_poi)
        via_display = via_poi["name"]
        via_access = via_poi.get("_endpoint_access") or _snap_evidence_for_wgs(
            *gcj02_to_wgs84(via_poi["lon"], via_poi["lat"]), via_display, via_node, G_mode,
        )
        via_entries = [{"node": via_node, "name": via_display, "info": via_info,
                        "ref": {"name": via_display, "type": "poi"}, "access": via_access}]

    ordered_nodes = [start_node] + [entry["node"] for entry in via_entries] + [end_node]
    for idx, (first, second) in enumerate(zip(ordered_nodes, ordered_nodes[1:]), start=1):
        if first == second:
            return {"error": "duplicate_via_point",
                    "message": f"第 {idx} 段的途经点与相邻地点落在同一路网位置，请调整途经点"}, None

    decision = _strategy_for_args(args, ctx)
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
            compute_route(G, ordered_nodes[i], ordered_nodes[i + 1], **route_kwargs)
            for i in range(len(ordered_nodes) - 1)
        ]
        direct = compute_route(G, start_node, end_node, **route_kwargs)
        constraints = route_kwargs["constraints"]
        max_distance_m = positive_budget(constraints, "max_distance_m")
        max_duration_s = positive_budget(constraints, "max_duration_s")
        composite_distance = sum(item["recommended_length_m"] for item in leg_results)
        composite_duration = round(sum(item["duration_min"] for item in leg_results), 1)
        budget_exceeded = (
            (max_distance_m is not None and composite_distance > max_distance_m + 0.15)
            or (max_duration_s is not None and composite_duration * 60 > max_duration_s + 3)
        )
        if budget_exceeded:
            fallback = compute_budgeted_ordered_route(
                G, ordered_nodes, constraints=constraints, weights=decision.weights,
                mode=mode, road_conditions=context["_route_conditions_snapshot"],
                weather_info=weather_info, strategy_name=decision.name,
            )
            if fallback is None:
                return {
                    "error": "route_budget_infeasible",
                    "message": "按当前途经顺序，找不到同时满足整程距离或时间上限的路线。请放宽上限或调整途经点。",
                }, None
            _apply_ordered_budget_fallback(
                leg_results, fallback, detour_cap=decision.detour_cap,
            )
    except BudgetSearchIncomplete as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    except ValueError as e:
        return {"error": "route_not_found", "message": str(e)}, None

    point_names = [entry["name"] for entry in via_entries]
    waypoint_names = [start_name] + point_names + [end_name]
    legs = [
        _route_payload(G, result, waypoint_names[i], waypoint_names[i + 1], mode)
        for i, result in enumerate(leg_results)
    ]
    direct_length = direct["recommended_length_m"] or direct["shortest_length_m"]
    total_length = sum(result["recommended_length_m"] for result in leg_results)
    total_shortest = sum(result["shortest_length_m"] for result in leg_results)
    shortest_duration = round(sum(leg["shortest_duration_min"] for leg in legs), 1)
    constraints = route_kwargs["constraints"]
    max_distance_m = positive_budget(constraints, "max_distance_m")
    max_duration_s = positive_budget(constraints, "max_duration_s")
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
        "steps": _merge_leg_steps(legs),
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
        "start": _endpoint_access_evidence(args.get("start"), start_node, G_mode, mode),
        "via": [
            entry.get("access") or _endpoint_access_evidence(entry.get("ref"), entry["node"], G_mode, mode)
            for entry in via_entries
        ],
        "end": _endpoint_access_evidence(args.get("end"), end_node, G_mode, mode),
        "max_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
    }
    via_ref = (via_entries[0]["ref"] if len(via_entries) == 1 else {
        "name": "、".join(point_names), "type": "multi",
        "points": [entry["ref"] for entry in via_entries],
    })
    _attach_route_state(
        payload, "via", args, context, G, decision,
        args["start"], args["end"], via=via_ref, travel_mode=mode,
    )
    verification_error = _audit_tool_route(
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
            direct_payload = _route_payload(G, direct, start_name, end_name, mode)
            _attach_route_state(direct_payload, "direct", args, context, G, decision,
                                args["start"], args["end"], travel_mode=mode)
            if _audit_tool_route(G, direct_payload, context, [start_node, end_node], "direct") is None:
                payload["direct_reference_length_m"] = round(direct_length, 1)
                payload["direct_reference_verified"] = True
        except Exception:
            logger.warning("无法核实不经途经点的路线参考", exc_info=True)
    payload["route_events"], payload["road_conditions_applied"], payload["road_condition_overview"] = route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    _annotate_live_traffic_route_effects(payload)
    return payload, {"route": payload, "route_kind": "via"}


def _tool_plan_itinerary(args, ctx):
    """Plan an ordered stop list and enforce the stated total-time budget."""
    ordered = ordered_via_request((ctx or {}).get("query", ""))
    if ordered:
        # Tool choice and itinerary arguments are model output. Reconstruct a
        # bare ordered trip from the actual request before any default loop,
        # dwell or invented budget can constrain it.
        query = ctx["query"]
        from agents.parser import detect_travel_mode

        mode, _explicit_mode = detect_travel_mode(query)
        constraints = {}
        if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)", query):
            constraints["avoid_steps"] = True
        if re.search(r"避坡|避开陡坡|少爬坡", query):
            constraints["slope"] = "avoid"
        return _tool_plan_via_route({
            "start": {"name": ordered["start"], "type": "poi"},
            "end": {"name": ordered["end"], "type": "poi"},
            "via_points": [{"name": name, "type": "poi"} for name in ordered["via"]],
            "mode": mode, "constraints": constraints,
        }, ctx)
    stops = args.get("stops")
    if not isinstance(stops, list) or not 1 <= len(stops) <= _MAX_VIA_POINTS:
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
    route, artifact = _tool_plan_via_route(route_args, ctx)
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
    minimum_travel = estimate_duration_min(measured, mode)
    duration_tolerance = 0.1 * leg_count + 0.05
    if (not math.isclose(distance, measured, abs_tol=max(0.15, 0.15 * leg_count))
            or not math.isclose(travel, sum(leg_times), abs_tol=duration_tolerance)
            or travel + duration_tolerance < minimum_travel):
        return {"error": "itinerary_verification_failed",
                "message": "行程的路网距离或通行时间与已核验路线不一致，不能据此判断时间预算。"}, None

    dwell_total = dwell * len(stops)
    total = travel + dwell_total
    try:
        hard_max_duration_s = positive_budget(route_args["constraints"], "max_duration_s")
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


def _tool_plan_multimodal_route(args, ctx):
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

    context, snapshot_error = _prepare_route_context(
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
    G_first = get_routing_index(G).for_mode(first_mode).graph
    start_node, start_name, err = _resolve_endpoint(args.get("start"), G_first)
    if err:
        return err, None
    start_access = _endpoint_access_evidence(args.get("start"), start_node, G_first, first_mode)

    decision = _strategy_for_args(args, ctx)
    legs_payload = []
    prev_node = start_node
    prev_name = start_name
    cumulative_len = 0.0
    cumulative_dur = 0.0
    recommended_all = []
    pois_all = []
    verification_segments = []

    for idx, leg in enumerate(legs_in):
        mode = leg.get("mode") or "walk"
        if mode not in ("walk", "bike", "drive"):
            mode = "walk"
        end_ref = leg.get("end")
        if not isinstance(end_ref, dict):
            return {"error": "invalid_leg_end",
                    "message": f"第 {idx + 1} 段终点格式不正确"}, None

        # 每段独立过滤路网（mode 不同 → G_mode 不同）
        G_mode = get_routing_index(G).for_mode(mode).graph
        end_node, end_name, err = _resolve_endpoint(end_ref, G_mode)
        if err:
            return err, None
        end_access = _endpoint_access_evidence(end_ref, end_node, G_mode, mode)
        leg_start_access = start_access if idx == 0 else None
        incoming_node = prev_node
        # 起点也要重新吸附到本段 G_mode（前一段终点是 walk-only 时可能不在本段图里）
        if prev_node not in G_mode:
            # 用前一终点坐标重新吸附，并限制/披露模式转换接驳距离。
            try:
                prev_lng, prev_lat = get_node_coords(G, prev_node)
                prev_node, leg_start_access, transfer_error = _snap_wgs_to_network(
                    prev_lng, prev_lat, G_mode, f"第 {idx + 1} 段换乘起点",
                )
                if transfer_error:
                    return {**transfer_error,
                            "message": f"第 {idx + 1} 段换乘点无法可靠接入当前出行方式的道路：{transfer_error['message']}"}, None
            except Exception:
                return {"error": "leg_start_unreachable",
                        "message": f"第 {idx + 1} 段起点在 {mode} 模式下无可达节点附近，"
                                   f"可调整换乘点位置"}, None
        elif idx > 0:
            prev_lng, prev_lat = get_node_coords(G_mode, prev_node)
            leg_start_access = _snap_evidence_for_wgs(
                prev_lng, prev_lat, f"第 {idx + 1} 段换乘起点", prev_node, G_mode,
            )

        transfer_gap_m = _unverified_transfer_gap_m(G, incoming_node, prev_node)
        if idx > 0 and transfer_gap_m > 3:
            return {"error": "transfer_unverified",
                    "message": f"第 {idx + 1} 段换乘点相隔约 {transfer_gap_m:.0f} 米，缺少可核对的接驳道路；请调整换乘点。",
                    "transfer_gap_m": round(transfer_gap_m, 1)}, None

        if prev_node == end_node:
            return {"error": "same_poi",
                    "message": f"第 {idx + 1} 段起终点相同，可省略该段"}, None

        via_name = (leg.get("via_name") or "").strip()
        via_access = None
        try:
            if via_name:
                via_node, via_display, err = _resolve_endpoint({"name": via_name}, G_mode)
                if err:
                    return err, None
                via_access = _endpoint_access_evidence(
                    {"name": via_display, "type": "poi"}, via_node, G_mode, mode,
                )
                result = compute_via_route(
                    G, prev_node, via_node, end_node,
                    constraints=args.get("constraints") or {},
                    weights=decision.weights, mode=mode,
                    road_conditions=conditions,
                    weather_info=weather_info,
                    strategy_name=decision.name, detour_cap=decision.detour_cap,
                )
                leg1 = _route_payload(G, result["leg1"], prev_name, via_display, mode)
                leg2 = _route_payload(G, result["leg2"], via_display, end_name, mode)
                leg_payload = {
                    "via": {"name": via_display},
                    "legs": [leg1, leg2],
                    "recommended": leg1["recommended"] + leg2["recommended"],
                    "recommended_edge_ids": (
                        leg1["recommended_edge_ids"] + leg2["recommended_edge_ids"]
                    ),
                    "steps": _merge_leg_steps([leg1, leg2]),
                    "recommended_length_m": result["total_length_m"],
                    "distance_m": result["total_length_m"],
                    "duration_min": round(leg1["duration_min"] + leg2["duration_min"], 1),
                    "mode": mode,
                    "pois": leg1["pois"] + leg2["pois"],
                }
                verification_segments.extend([
                    {"route": leg1, "start_node": prev_node,
                     "end_node": via_node, "mode": mode},
                    {"route": leg2, "start_node": via_node,
                     "end_node": end_node, "mode": mode},
                ])
            else:
                result = compute_route(
                    G=G, start_node=prev_node, end_node=end_node,
                    constraints=args.get("constraints") or {},
                    weights=decision.weights, mode=mode,
                    road_conditions=conditions,
                    weather_info=weather_info,
                    strategy_name=decision.name, detour_cap=decision.detour_cap,
                )
                leg_payload = _route_payload(G, result, prev_name, end_name, mode)
                verification_segments.append({
                    "route": leg_payload, "start_node": prev_node,
                    "end_node": end_node, "mode": mode,
                })
        except BudgetSearchIncomplete as e:
            return {"error": "route_search_incomplete",
                    "message": f"第 {idx + 1} 段预算搜索尚未完成：{e}"}, None
        except ValueError as e:
            return {"error": "route_not_found",
                    "message": f"第 {idx + 1} 段（{mode}：{prev_name}→{end_name}）不可达：{e}"}, None

        leg_payload["endpoint_access"] = {
            "start": leg_start_access,
            "end": end_access,
            "via": via_access,
            "max_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
        }

        legs_payload.append(leg_payload)
        cumulative_len += float(leg_payload["recommended_length_m"] or 0)
        cumulative_dur += float(leg_payload["duration_min"] or 0)
        recommended_all += leg_payload["recommended"]
        pois_all += leg_payload.get("pois") or []
        prev_node = end_node
        prev_name = end_name

    route_constraints = args.get("constraints") or {}
    try:
        multimodal_max_distance = positive_budget(route_constraints, "max_distance_m")
        multimodal_max_duration = positive_budget(route_constraints, "max_duration_s")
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
            fallback = compute_budgeted_multimodal_route(
                G, verification_segments, constraints=route_constraints,
                weights=decision.weights, road_conditions=conditions,
                weather_info=weather_info, strategy_name=decision.name,
            )
        except BudgetSearchIncomplete as exc:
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
                detour_cap=decision.detour_cap,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": "route_search_incomplete",
                    "message": f"多方式预算路线无法安全转换为展示路线：{exc}"}, None
        _refresh_multimodal_composites(legs_payload)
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
    merged_steps = _merge_leg_steps(legs_payload)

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
            "max_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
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
    _attach_route_state(
        payload, "multimodal", args, context, G, decision,
        args["start"], legs_in[-1]["end"], legs=state_legs,
        travel_mode=legs_payload[0]["mode"],
    )
    report = verify_segmented_route_result(
        G, payload, road_conditions=context.get("_route_conditions_snapshot"),
        expected_kind="multimodal", segments=verification_segments,
        duration_context_available=_duration_snapshot(context)[0],
        weather_info=_duration_snapshot(context)[1],
        task_revision=context.get("task_revision"),
    )
    if report["status"] != "pass":
        return {"error": "route_verification_unknown" if report["status"] == "unknown"
                else "route_verification_failed",
                "message": _verification_failure_message(
                    report, "换乘路线的实际道路、出行方式或显示线无法核对，本次不展示路线。",
                ),
                "route_verification": report}, None
    geometry_error = _audit_segment_geometry(G, verification_segments)
    if geometry_error:
        _merge_display_geometry_check(report, geometry_error)
        return {"error": "route_verification_unknown" if geometry_error["status"] == "unknown"
                else "route_verification_failed",
                "message": "换乘路线画线与实际选用道路不一致，本次不展示路线。",
                "route_verification": report}, None
    _merge_display_geometry_check(report)
    payload["route_verification"] = report
    # Each segment has its own mode. A walk-only event must not be presented as
    # affecting a bike segment, even when both use the same physical road.
    all_notices, by_id, overview_by_id = [], {}, {}
    for index, leg in enumerate(legs_payload, start=1):
        leg_mode = leg["mode"]
        leg["route_events"], leg["road_conditions_applied"], leg["road_condition_overview"] = route_condition_notices(
            get_routing_index(G).for_mode(leg_mode).graph, conditions, leg_mode,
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
    _annotate_live_traffic_route_effects(payload)
    payload["road_condition_overview"] = list(overview_by_id.values())
    payload["road_conditions_applied"] = len(overview_by_id)
    payload["road_condition_scope"] = "multi_mode"
    return payload, {"route": payload, "route_kind": "multimodal"}


def _tour_clause_is_negated(text, position):
    prefix = str(text or "")[:position]
    clause = re.split(r"[，,。；;！？!\n]|但是|不过|然而|但", prefix)[-1]
    return bool(re.search(r"(?:不想|不愿(?:意)?|不希望|不要|不去|(?:先)?别|避免|避开|排除)\s*$", clause))


def _infer_excluded_tour_poi_names(query):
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
            poi, _ = find_poi_ambiguous(candidate)
            if poi:
                excluded.add(poi.get("name", candidate))
    return excluded


def _infer_explicit_tour_poi_names(query):
    """Recover named tour stops from an explicit multi-place tour request.

    This is a guard against a model call that selects plan_tour but omits the
    poi_names argument. Generic campus-tour requests remain category-driven.
    """
    text = str(query or "").strip()
    excluded = _infer_excluded_tour_poi_names(text)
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
        poi, _ = find_poi_ambiguous(candidate)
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


def _tool_plan_tour(args, ctx):
    context, snapshot_error = _prepare_route_context(
        ctx, route_modes=args.get("mode") or "walk",
    )
    if snapshot_error:
        return snapshot_error, None
    G, G_mode, mode, weather_info = _plan_common(args, context)

    theme = (args.get("theme") or "scenery").strip()
    theme_map = {
        "sakura": {"subcategory": "sakura"},
        "lake": {"subcategory": "lake"},
        "landmark": {"subcategory": "landmark"},
        "scenery": {"poi_type": "scenery"},
    }
    sel = theme_map.get(theme, {"poi_type": "scenery"})
    max_pois = max(2, min(int(args.get("max_pois", _TOUR_DEFAULT_MAX_POIS) or _TOUR_DEFAULT_MAX_POIS), 8))
    query = context.get("query")
    excluded_names = _infer_excluded_tour_poi_names(query)
    model_stops = (context.get("_semantic_request") or {}).get("tour_stops") if context.get("_model_dialogue") else None
    requested_names = [str(name).strip() for name in (model_stops or args.get("poi_names") or []) if str(name).strip()]
    if not model_stops:
        inferred_names, inferred_missing = _infer_explicit_tour_poi_names(query)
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
        if (find_poi_ambiguous(name)[0] or {}).get("name", name) not in excluded_names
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
            poi, matches = find_poi_ambiguous(name)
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
        pois = search_by_category(
            season=args.get("season"), include_minor=False,
            limit=min(max_pois + len(excluded_names), 24), **sel,
        )
        pois = [poi for poi in pois if poi.get("name") not in excluded_names][:max_pois]
    if not requested_names and theme != "scenery" and len(pois) < 2:
        # 主题点太少时并入全校风景点
        additional = search_by_category(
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
        start_node, start_name, err = _resolve_endpoint(start_ref, G_mode)
        if err:
            return err, None
        start_access = _endpoint_access_evidence(start_ref, start_node, G_mode, mode)

    poi_nodes = []
    for p in pois:
        try:
            lng_wgs, lat_wgs = gcj02_to_wgs84(p["lon"], p["lat"])
            node, access, snap_error = _snap_wgs_to_network(
                lng_wgs, lat_wgs, G_mode, p.get("name", "游览地点"),
            )
            if snap_error:
                continue
        except Exception:
            continue
        p2 = dict(p)
        p2["importance"] = importance_score(p)
        p2["_endpoint_access"] = access
        poi_nodes.append((p2, node))

    loop = bool(args.get("loop", True)) if start_node is None else bool(args.get("loop", True))
    decision = _strategy_for_args(args, ctx)
    try:
        result = compute_tour_route(
            G, poi_nodes, start_node=start_node, loop=loop,
            constraints=args.get("constraints") or {}, weights=decision.weights,
            mode=mode, max_total_m=_TOUR_MAX_TOTAL_M, weather_info=weather_info,
            road_conditions=context["_route_conditions_snapshot"],
            strategy_name=decision.name, detour_cap=decision.detour_cap,
        )
    except BudgetSearchIncomplete as e:
        return {"error": "route_search_incomplete", "message": str(e)}, None
    tour_constraints = args.get("constraints") or {}
    try:
        tour_max_distance = positive_budget(tour_constraints, "max_distance_m")
        tour_max_duration = positive_budget(tour_constraints, "max_duration_s")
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
            fallback = compute_budgeted_ordered_route(
                G, sequence, constraints=tour_constraints, weights=decision.weights,
                mode=mode, road_conditions=context["_route_conditions_snapshot"],
                weather_info=weather_info, strategy_name=decision.name,
            )
        except BudgetSearchIncomplete as exc:
            return {"error": "route_search_incomplete", "message": str(exc)}, None
        if fallback is None:
            return {
                "error": "tour_budget_infeasible",
                "message": "按当前景点顺序，找不到同时满足整程距离或时间上限的游览路线。请放宽上限或减少景点。",
            }, None
        try:
            _apply_ordered_budget_fallback(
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
        legs_payload.append(_route_payload(G, leg, a, b, mode))

    ordered_public = [_poi_public(p) for p in result["ordered_pois"]]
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
        "steps": _merge_leg_steps(legs_payload),
        "recommended_length_m": result["total_length_m"],
        "distance_m": result["total_length_m"],
        "budget_fallback": bool(result.get("budget_fallback")),
        "budget_search_ms": result.get("budget_search_ms"),
        "mode": mode,
        "strategy": decision.as_dict(),
        "endpoint_access": {
            "start": start_access,
            "places": [p.get("_endpoint_access") for p in result["ordered_pois"]],
            "max_snap_m": _MAX_ENDPOINT_ACCESS_SNAP_M,
        },
    }
    state_pois = [{"name": p["name"], "type": "poi"} for p in ordered_public]
    state_start = args.get("start") or state_pois[0]
    state_end = state_start if result["loop"] else state_pois[-1]
    _attach_route_state(
        payload, "tour", args, context, G, decision,
        state_start, state_end,
        tour={"theme": theme, "pois": state_pois, "loop": result["loop"]},
        travel_mode=mode,
    )
    verification_error = _audit_tool_tour(
        G, payload, context, result, poi_nodes, start_node, mode,
    )
    if verification_error:
        return verification_error, None
    payload["route_events"], payload["road_conditions_applied"], payload["road_condition_overview"] = route_condition_notices(
        G_mode, context["_route_conditions_snapshot"], mode, payload["recommended_edge_ids"],
        include_overview=True,
    )
    _annotate_live_traffic_route_effects(payload)
    return payload, {"route": payload, "route_kind": "tour"}


def _tool_get_weather(args, ctx):
    if isinstance(ctx, dict):
        if "_route_weather_snapshot" not in ctx:
            ctx["_route_weather_snapshot"] = _weather_snapshot()
        snapshot = ctx["_route_weather_snapshot"]
    else:
        snapshot = _weather_snapshot()
    pub = _weather_public(snapshot)
    if not pub:
        return {"error": "weather_unavailable", "message": "天气暂时获取不到"}, None
    return pub, None


def _tool_get_live_traffic(args, ctx):
    from spatial import live_traffic

    snapshot = live_traffic.fetch_live_traffic()
    matched = None
    if snapshot.get("status") == "ok" and snapshot.get("freshness") == "fresh":
        try:
            graph = _ensure_graph()
            if graph is not None:
                drive_graph = get_routing_index(graph).for_mode("drive").graph
                matched = live_traffic.match_traffic_roads(
                    drive_graph, snapshot.get("roads") or [],
                    fetched_at_epoch=snapshot.get("fetched_at_epoch"),
                    freshness=snapshot.get("freshness"),
                )
        except Exception as error:
            logger.warning("实时交通结果映射不可用 (%s)", type(error).__name__)
    limit = args.get("limit", 20)
    if isinstance(limit, bool):
        limit = 20
    try:
        limit = max(1, min(30, int(limit)))
    except (TypeError, ValueError):
        limit = 20
    result = live_traffic.public_snapshot(
        snapshot, matched, limit=limit,
        road_name=args.get("road_name") if isinstance(args.get("road_name"), str) else None,
    )
    if result.get("status") == "unavailable":
        result.setdefault("message", "目前无法取得可用的实时交通信息。")
    return result, None


def _tool_list_road_conditions(args, ctx):
    try:
        conds = list_conditions(strict=True)
    except RoadConditionsUnavailableError:
        return {
            "error": "road_conditions_unavailable",
            "message": "当前路况数据暂不可用，不能确认是否存在管制信息；请稍后再试。",
        }, None
    out = []
    for c in conds:
        road = (c.get("edge") or {}).get("road_name", "")
        action = c.get("action")
        source = c.get("source") or {}
        source_kind = source.get("kind", "manager_record")
        source_labels = [str(label).strip() for label in (source.get("source_labels") or [])
                        if str(label).strip()]
        if source_labels:
            source_label = "、".join(source_labels)
        elif source_kind == "vision_job":
            source_label = "无人机影像"
        elif source_kind == "manager_photo":
            source_label = "管理人员现场确认"
        elif source_kind == "campus_notice_board":
            source_label = "校内公告栏"
        elif source_kind == "shuttle_notice":
            source_label = "校车运行公告"
        elif source_kind == "clue":
            source_label = "路况线索"
        else:
            source_label = str(source.get("source_label") or "管理台事件记录")
        audit = c.get("audit") or []
        observation_time = source.get("captured_at") or c.get("created_at")
        condition = {
            "id": c.get("id"),
            "name": c.get("name", ""),
            "type_label": CONDITION_LABELS.get(c.get("type"), c.get("type", "")),
            "action": action or "legacy_rule",
            "action_label": {"notice": "提示", "slowdown": "缓行", "closure": "禁止通行"}.get(
                action, "按原有事件规则"
            ),
            "affected_modes": c.get("affected_modes") or [],
            "cost_multiplier": c.get("cost_multiplier"),
            "road_name": road,
            "location": (road + "路段") if road else "",
            "description": (c.get("description") or "")[:100],
            "observation_time": observation_time,
            "confirmed_time": c.get("created_at") or next((
                item.get("at") for item in reversed(audit)
                if item.get("action") in {"created", "confirmed"}
            ), None),
            "start_time": c.get("start_time"),
            "end_time": c.get("end_time") or None,
            "status": "confirmed_active",
            "source_kind": source_kind,
            "source_label": source_label,
            "confirmation_note": source.get("field_confirmation") or "",
            "route_effect": {
                "action": action or "legacy_rule",
                "affected_modes": c.get("affected_modes") or [],
                "cost_multiplier": c.get("cost_multiplier"),
            },
        }
        direction = c.get("direction", "both")
        condition["direction"] = direction
        condition["direction_label"] = {
            "both": "双向", "forward": "地图 A → B", "reverse": "地图 B → A",
        }.get(direction, "方向待核实")
        if direction != "both":
            condition["route_effect"]["direction"] = direction
        if source.get("kind") == "vision_job":
            condition["vision_evidence"] = {
                "job_id": source.get("job_id"),
                "candidate_index": source.get("candidate_index"),
                "candidate_kind": source.get("candidate_kind"),
                "region_id": source.get("region_id"),
                "observation_time": source.get("captured_at"),
                "reviewed_at": source.get("reviewed_at"),
                "reviewed_by": source.get("reviewed_by"),
                "review_note": (source.get("review_note") or "")[:500],
                "evidence_reference": source.get("evidence_reference") or {},
                "road_association": source.get("road_association"),
                "associated_edge": source.get("associated_edge") or {},
                "association_history": (source.get("association_history") or [])[-3:],
                "field_confirmation": (source.get("field_confirmation") or "")[:300],
            }
        if source.get("kind") == "clue":
            condition["clue_evidence"] = {
                "clue_ids": list(source.get("clue_ids") or []),
                "primary_clue_id": source.get("primary_clue_id"),
                "source_labels": list(source.get("source_labels") or []),
            }
        out.append(condition)
    return {"conditions": out, "count": len(out),
            "message": "当前没有生效的路况信息" if not out else ""}, None


def _tool_ask_user(args, ctx):
    question = (args.get("question") or "").strip() or "能再说得具体一点吗？"
    options = [str(o)[:30] for o in (args.get("options") or [])][:_MAX_CLARIFY_OPTIONS]
    slot = args.get("slot")
    allowed = {"start", "destination", "activity", "sport", "selection", "follow_up", "other"}
    if slot is not None and (not isinstance(slot, str) or slot not in allowed):
        return {"error": "invalid_clarification_slot", "message": "澄清类型不支持"}, None
    result = {"question": question, "options": options}
    if slot is not None:
        result["slot"] = slot
    return result, {"clarify": dict(result)}


def _tool_suggest_followup(args, ctx):
    raw = args.get("suggestions") or []
    suggestions = []
    for s in raw[:3]:
        if not isinstance(s, dict):
            continue
        label = str(s.get("label", ""))[:10]
        query = str(s.get("query", ""))[:200]
        if label and query:
            suggestions.append({"label": label, "query": query})
    if not suggestions:
        return {"suggestions": []}, None
    return {"suggestions": suggestions}, {"suggestions": suggestions}


def _normalize_clue_place(value) -> str:
    return re.sub(r"[\s，。；：、,.;:!?！？/\\\-_]+", "", str(value or "").strip()).casefold()[:40]


def _tool_query_road_clues(args, ctx):
    from spatial import road_clues

    status = args.get("status")
    if status is not None and status not in road_clues.STATUSES:
        return {"error": "invalid_clue_status", "message": "线索状态筛选无效"}, None
    kind = args.get("kind")
    if kind is not None and kind not in road_clues.registry:
        return {"error": "invalid_clue_kind", "message": "线索来源筛选无效"}, None
    try:
        limit = int(args.get("limit", 10))
    except (TypeError, ValueError):
        return {"error": "invalid_limit", "message": "条数上限无效"}, None
    limit = max(1, min(limit, 20))
    statuses = None if status else {"adopted", "pending", "reviewing"}
    try:
        rows = road_clues.list_clues(
            status=status, statuses=statuses, kind=kind,
            keyword=str(args.get("keyword") or "").strip() or None,
        )
    except road_clues.ClueStoreUnavailable:
        return {
            "error": "road_clues_unavailable",
            "message": "路况线索暂时无法读取，不能确认是否有相关线索；请稍后再试。",
        }, None
    near = args.get("near")
    if near is not None:
        if not isinstance(near, dict):
            return {"error": "invalid_near", "message": "附近线索参数无效"}, None
        crs = str(near.get("crs") or "").strip().upper().replace("-", "")
        if crs != "GCJ02":
            return {
                "error": "near_crs_required",
                "message": "附近线索查询必须明确坐标系为 GCJ02，不能猜测。",
            }, None
        try:
            rows = road_clues.clues_near(
                rows, float(near.get("lng")), float(near.get("lat")),
                float(near.get("radius_m", 300)),
            )
        except (TypeError, ValueError):
            return {"error": "invalid_near", "message": "附近线索坐标或半径无效"}, None
    items = []
    for row in rows[:limit]:
        road_names = []
        for candidate in row.get("edge_candidates") or []:
            name = str(candidate.get("road_name") or "").strip()
            if name and name not in road_names:
                road_names.append(name)
        adopted = row.get("status") == "adopted"
        items.append({
            "clue_id": row.get("clue_id"),
            "kind": row.get("kind"),
            "source_label": row.get("source_label"),
            "trust_level": row.get("trust_level"),
            "status": row.get("status"),
            "status_label": road_clues.STATUS_LABELS.get(row.get("status"), row.get("status")),
            "summary": row.get("summary"),
            "confidence": row.get("confidence"),
            "valid_from": row.get("valid_from"),
            "valid_to": row.get("valid_to"),
            "road_names": road_names,
            "condition_ids": row.get("condition_ids") or [],
            "reported_at": row.get("reported_at"),
            "verified": adopted,
            "verification_note": (
                "已采纳，可在路况事件库核对" if adopted
                else "线索尚未核实，不能当作已确认封路、施工或积水"
            ),
        })
    return {
        "clues": items,
        "count": len(items),
        "status_scope": sorted(statuses) if statuses else [status],
        "message": "" if items else "没有找到符合条件的路况线索。",
    }, None


def _run_with_hard_deadline(work, deadline_monotonic, *, on_timeout=None):
    """Run one work unit under a hard wall-clock limit.

    The worker thread cannot be killed; ``on_timeout`` lets the caller set a
    cancel flag so the worker stops before doing more work, and its late result
    is discarded so the tool always answers inside the advertised window. The
    cooperative deadline is installed inside the worker because context
    variables do not cross threads.
    """
    from agents.deadline import shared_deadline

    outcome: dict = {}

    def worker():
        try:
            with shared_deadline(deadline_monotonic):
                outcome["value"] = work()
        except BaseException as exc:  # re-raised in the caller thread
            outcome["error"] = exc

    thread = threading.Thread(target=worker, name="road-clue-collect", daemon=True)
    thread.start()
    thread.join(max(0.0, deadline_monotonic - time.monotonic()))
    if thread.is_alive():
        if on_timeout is not None:
            on_timeout()
        raise TimeoutError("clue work exceeded its hard deadline")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _tool_collect_road_clues(args, ctx):
    from agents.deadline import current_deadline
    from spatial import road_clues

    tool_started = time.monotonic()
    source = str(args.get("source") or "web").strip()
    if source not in {"web", "official_notice"}:
        return {"error": "invalid_tool_request", "message": "采集来源不支持。"}, None
    query = str(args.get("query") or "").strip()
    place = str(args.get("place") or "").strip()
    url = str(args.get("url") or "").strip()
    notice_text = str(args.get("notice_text") or "").strip()
    if source == "official_notice":
        if len(notice_text) < 10:
            return {
                "error": "invalid_tool_request",
                "message": "登记官方通知需要至少 10 个字的通知原文。",
            }, None
    elif not (query or place or url):
        return {"error": "invalid_tool_request", "message": "请提供道路、地点或网页链接。"}, None
    place_key = _normalize_clue_place(
        place or (notice_text[:40] if source == "official_notice" else "") or query or url)
    turn_key = "|".join([
        str((ctx or {}).get("uid") or "anon"),
        _normalize_clue_place(f"{place}|{query}|{url}|{notice_text[:40]}"),
    ])
    if source == "official_notice":
        def collect():
            confidence = args.get("confidence")
            try:
                confidence = 0.5 if confidence is None else float(confidence)
            except (TypeError, ValueError):
                confidence = 0.5
            return road_clues.registry["official_notice"].fetch(
                text=notice_text,
                summary=args.get("summary"),
                draft=args.get("draft") if isinstance(args.get("draft"), dict) else {},
                confidence=confidence,
                source_url=url or None,
                source_tags=["official_notice", "agent_collected"],
            )
    else:
        def collect():
            return road_clues.registry["web"].fetch(query=query, url=url, limit=3)

    # The 8 second budget covers the whole tool call: collection, persistence
    # and the clue-store write. Persisting is inside the bounded worker so a
    # slow store can never let the tool report success after the deadline.
    created: list = []
    cancelled = threading.Event()
    collect_deadline = tool_started + 8.0
    outer_deadline = current_deadline()
    if outer_deadline is not None:
        collect_deadline = min(collect_deadline, outer_deadline)

    def check_deadline():
        if cancelled.is_set() or time.monotonic() >= collect_deadline:
            raise TimeoutError("clue collection exceeded its deadline")

    def collect_and_persist():
        check_deadline()
        try:
            allowed, retry_after = road_clues.claim_collect(place_key)
        except (OSError, ValueError):
            return {"kind": "unavailable"}
        check_deadline()
        if not allowed:
            return {"kind": "rate_limited", "retry_after_seconds": retry_after}
        if not road_clues.claim_turn_attempt(turn_key):
            return {"kind": "already_attempted"}
        check_deadline()
        candidates = collect()
        for candidate in (candidates or [])[:3]:
            check_deadline()
            road_clues.create_clue(
                candidate,
                actor="agent",
                cancel_event=cancelled,
                deadline_monotonic=collect_deadline,
                on_created=created.append,
            )
        return {"kind": "completed"}

    try:
        work_result = _run_with_hard_deadline(
            collect_and_persist, collect_deadline, on_timeout=cancelled.set)
    except TimeoutError:
        partial = [row["clue_id"] for row in list(created)]
        return {
            "error": "unavailable",
            "message": ("采集或登记超过 8 秒，已停止等待，本次结果不完整；请稍后重新查询。"
                        if partial else "暂时查不到可靠信息，请稍后再试。"),
            **({"created_clue_ids": partial} if partial else {}),
        }, None
    except road_clues.ClueSourceUnavailable:
        return {"error": "unavailable", "message": "暂时查不到可靠信息，请稍后再试。"}, None
    except ValueError as error:
        return {"error": "invalid_tool_request", "message": str(error)[:200]}, None
    except road_clues.ClueStoreUnavailable:
        partial = [row["clue_id"] for row in list(created)]
        return {
            "error": "unavailable",
            "message": "暂时查不到可靠信息，请稍后再试。",
            **({"created_clue_ids": partial} if partial else {}),
        }, None
    except (RuntimeError, OSError):
        return {"error": "unavailable", "message": "暂时查不到可靠信息，请稍后再试。"}, None
    if work_result["kind"] == "unavailable":
        return {"error": "unavailable", "message": "暂时查不到可靠信息，请稍后再试。"}, None
    if work_result["kind"] == "rate_limited":
        retry_after = work_result["retry_after_seconds"]
        return {
            "error": "clue_collect_rate_limited",
            "message": f"同一地点刚采集过，请约 {max(1, retry_after // 60)} 分钟后再查。",
            "retry_after_seconds": retry_after,
        }, None
    if work_result["kind"] == "already_attempted":
        return {
            "error": "clue_collect_already_attempted",
            "message": "同一问题本轮已经采集过；请根据已有线索回答，不要重复采集。",
        }, None
    return {
        "status": "ok",
        "source": source,
        "clues": [{
            "clue_id": row["clue_id"],
            "summary": row["summary"],
            "status": row["status"],
            "source_label": row["source_label"],
        } for row in created],
        "count": len(created),
        "message": (f"已登记 {len(created)} 条待复核线索；采纳前不会影响路线。"
                    if created else "没有检索到可登记的线索。"),
    }, None


def _tool_report_field_clue(args, ctx):
    from spatial import road_clues

    place = str(args.get("place") or "").strip()
    description = str(args.get("description") or "").strip()
    if not place and not description:
        return {"error": "invalid_tool_request", "message": "请提供现场地点或描述。"}, None
    coord = args.get("coord")
    crs = None
    if coord is not None:
        if not isinstance(coord, dict):
            return {"error": "invalid_coord", "message": "坐标格式无效。"}, None
        crs = str(coord.get("crs") or "").strip().upper().replace("-", "")
        if crs not in {"GCJ02", "WGS84"}:
            return {
                "error": "coord_crs_required",
                "message": "请明确坐标是 GCJ02 还是 WGS84，不能猜测。",
            }, None
        try:
            lng, lat = float(coord.get("lng")), float(coord.get("lat"))
        except (TypeError, ValueError):
            return {"error": "invalid_coord", "message": "坐标格式无效。"}, None
        if crs == "WGS84":
            lng, lat = wgs84_to_gcj02(lng, lat)
        coord = {"lng": lng, "lat": lat}
    graph = None
    try:
        graph = _ensure_graph()
    except Exception:
        logger.warning("现场上报暂时无法读取路网，候选路段留空", exc_info=True)
    try:
        candidates = road_clues.registry["ugc_report"].fetch(
            place=place,
            coord=coord,
            description=description,
            media_ref=str(args.get("media_id") or "").strip() or None,
            graph=graph,
            input_crs=crs,
        )
        row = road_clues.create_clue(candidates[0], actor="agent")
    except road_clues.ClueStoreUnavailable:
        return {"error": "unavailable", "message": "线索暂时无法登记，请稍后再试。"}, None
    except ValueError as error:
        return {"error": "invalid_tool_request", "message": str(error)[:200]}, None
    return {
        "clue_id": row["clue_id"],
        "status": row["status"],
        "status_label": road_clues.STATUS_LABELS.get(row["status"], row["status"]),
        "candidate_count": len(row.get("edge_candidates") or []),
        "message": "已登记，待核实。",
    }, None


_EXECUTORS = {
    "resolve_poi": _tool_resolve_poi,
    "get_place_details": _tool_get_place_details,
    "search_poi_candidates": _tool_search_poi_candidates,
    "find_reachable_places": _tool_find_reachable_places,
    "compare_routes": _tool_compare_routes,
    "plan_route": _tool_plan_route,
    "plan_via_route": _tool_plan_via_route,
    "plan_itinerary": _tool_plan_itinerary,
    "plan_multimodal_route": _tool_plan_multimodal_route,
    "plan_tour": _tool_plan_tour,
    "get_weather": _tool_get_weather,
    "get_live_traffic": _tool_get_live_traffic,
    "list_road_conditions": _tool_list_road_conditions,
    "query_road_clues": _tool_query_road_clues,
    "collect_road_clues": _tool_collect_road_clues,
    "report_field_clue": _tool_report_field_clue,
    "ask_user": _tool_ask_user,
    "suggest_followup": _tool_suggest_followup,
}


def execute_tool(name: str, args: dict, ctx: dict = None) -> tuple:
    """执行工具。返回 (result_for_llm, artifact_or_None)。

    artifact 用于 planner 组装最终响应（route / candidates / clarify）。
    任何内部异常都转为 error dict 回注，不抛出。
    """
    executor = _EXECUTORS.get(name)
    if executor is None:
        return {"error": "unknown_tool", "message": f"工具 {name} 不存在"}, None
    if not isinstance(args, dict):
        args = {}
    if isinstance(ctx, dict):
        if name == "collect_road_clues":
            if str(args.get("source") or "web").strip() == "web":
                query = args.get("query") or args.get("place") or args.get("url")
                key = _normalize_clue_place(query)
                attempts = ctx.get("_route_scene_collection_attempts")
                if not isinstance(attempts, list):
                    attempts = []
                    ctx["_route_scene_collection_attempts"] = attempts
                if key and key not in attempts:
                    attempts.append(key)
                    del attempts[:-20]
            ctx.pop("_route_scene_evidence_query", None)
        elif name == "report_field_clue":
            ctx.pop("_route_scene_evidence_query", None)
    started = time.perf_counter()
    try:
        result, artifact = executor(args, ctx)
        route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
        if isinstance(route, dict):
            timings = route.get("timings_ms")
            if not isinstance(timings, dict):
                leg_timings = []
                for leg in route.get("legs") or []:
                    if isinstance(leg, dict):
                        leg_timings.append(leg.get("timings_ms"))
                tour = route.get("tour")
                if isinstance(tour, dict):
                    for leg in tour.get("legs") or []:
                        if isinstance(leg, dict):
                            leg_timings.append(leg.get("timings_ms"))
                timings = add_timings(*leg_timings)
            timings = normalize_timings(timings)
            measured = sum(timings[key] for key in timings if key != "agent")
            elapsed_ms = (time.perf_counter() - started) * 1000
            timings["response_build"] = round(
                timings["response_build"] + max(0.0, elapsed_ms - measured), 3
            )
            route["timings_ms"] = normalize_timings(timings)
            if isinstance(result, dict):
                result["timings_ms"] = route["timings_ms"]
        return result, artifact
    except RoadConditionsUnavailableError:
        logger.exception("工具 %s 无法将当前路况安全应用到路网", name)
        return {
            "error": "road_conditions_unavailable",
            "message": "当前管制信息无法与路网对应，暂时不能可靠规划路线。",
        }, None
    except Exception as e:
        logger.exception("工具 %s 执行异常", name)
        return {"error": "tool_exception", "message": f"{type(e).__name__}: {e}"}, None


def result_to_json(result: dict, max_len: int = 4000) -> str:
    """工具结果压缩为 LLM 可读的 JSON 文本（截断路径坐标等大体量字段）。

    路径坐标对 LLM 决策无用且极占 token，只保留统计信息；
    完整坐标由 planner 从 artifact 里取，直接进 API 响应。
    """
    compact = {}
    for k, v in result.items():
        if k in ("recommended", "shortest"):
            compact[k] = f"[{len(v)} 个坐标点]" if isinstance(v, list) else v
        elif k == "steps":
            compact[k] = f"[{len(v)} 条转向指令]" if isinstance(v, list) else v
        elif k == "legs":
            compact[k] = [
                {kk: (f"[{len(vv)} 个坐标点]" if kk in ("recommended", "shortest") and isinstance(vv, list)
                      else (f"[{len(vv)} 条转向指令]" if kk == "steps" and isinstance(vv, list)
                            else ("[略]" if kk == "pois" else vv)))
                 for kk, vv in leg.items()}
                for leg in v
            ] if isinstance(v, list) else v
        elif k == "pois" and isinstance(v, list):
            compact[k] = [p.get("name", "") for p in v][:10]
        else:
            compact[k] = v
    text = json.dumps(compact, ensure_ascii=False)
    return text[:max_len]
