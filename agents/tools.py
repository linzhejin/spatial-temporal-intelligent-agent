"""珞珈智行 — Agent 工具箱（LLM function calling 的工具定义与执行器）。

设计原则（v2 全 Agent 架构）：
- LLM 只做决策，不做计算：坐标转换、路网吸附、Dijkstra、顺路比、游览排序全部在此
- 所有工具返回 dict（可 JSON 序列化），失败返回 {"error": ..., "message": ...}
  由 planner 回注给 LLM 自我修正，不抛异常中断循环
- 涉及校内地点的信息一律来自这里（resolve_poi / search_poi_candidates），
  配合系统提示约束 LLM 不编造校内设施
"""

import json
import logging
import math
import os  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
import re
import time

from agents import route_state as route_state_module
from agents.reachability_components import (
    _ReachabilityCandidatePool,  # noqa: F401 - compatibility export.
    _ReachabilityPathPolicy,  # noqa: F401 - compatibility export.
    _ReachabilitySearchState,  # noqa: F401 - compatibility export.
)
from agents import route_reuse as route_reuse_module
from agents import route_comparison
from agents import route_snapshot
from agents import road_condition_tool
from agents import route_payload
from agents.tool_route_audit import ToolRouteAuditDependencies, audit_tool_route
from spatial.poi import (
    find_poi_ambiguous,
    search_by_category,  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
    search_pois,  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
    load_pois, importance_score, _flatten_poi, source_refs_for_poi,
    filter_reported_absent_provider_results,
    has_source_backed_record,  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
)
from spatial.poi_taxonomy import (
    ACTIVITY_LABELS,
    ACTIVITY_SUBCATEGORIES,  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
    activities_for_poi,
    matches_activities,  # noqa: F401 - resolved through agents.tools by poi_tool_handlers
    resolve_activity_query,
    resolve_activity_sequence,  # noqa: F401 - planner imports this module-level helper.
)
from spatial.network import get_network, load_or_download_network, get_nearest_node, get_node_coords
from spatial.routing import (
    BudgetSearchIncomplete, RouteNoPathError,
    compute_route,
    compute_via_route,
    compute_tour_route,  # noqa: F401 - resolved through agents.tools by tour_tool_handlers
    compute_budgeted_ordered_route,
    compute_budgeted_multimodal_route,  # noqa: F401 - resolved through agents.tools by multimodal_route_tools
    rank_via_candidates,
    estimate_duration_min,  # noqa: F401 - resolved through agents.tools by itinerary_tool_handlers
    MODE_SPEEDS_KMH, build_turn_by_turn,
    path_environment_summary,
)
from spatial.routing_index import get_routing_index
from spatial.coord_transform import gcj02_to_wgs84, wgs84_to_gcj02
from spatial import amap_poi
from spatial import temporal_routing
from spatial.amap_poi import navigation_wgs
from spatial.road_conditions import (
    list_conditions, CONDITION_LABELS, apply_conditions_to_graph,  # noqa: F401 - reachability_tools service
    route_condition_notices,  # noqa: F401 - resolved through agents.tools by tour_tool_handlers
    active_condition_overview,
    RoadConditionsUnavailableError,
)
from spatial.route_constraints import positive_budget  # noqa: F401 - itinerary_tool_handlers service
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
from agents.tool_schemas import (
    TOOL_NAMES,  # noqa: F401 - compatibility export for existing callers.
    TOOL_SCHEMAS,  # noqa: F401 - compatibility export for existing callers.
    _ENDPOINT_SCHEMA,  # noqa: F401 - dialogue schema extension uses this import path.
    _MAX_CLARIFY_OPTIONS,
    _MAX_VIA_POINTS,
    _PREFERENCE_SCHEMA,  # noqa: F401 - dialogue schema extension uses this import path.
)
from agents.road_clue_tools import (
    collect_road_clues as _tool_collect_road_clues,
    normalize_clue_place as _normalize_clue_place,
    query_road_clues as _tool_query_road_clues,
    report_field_clue as _report_field_clue,
    run_with_hard_deadline as _run_with_hard_deadline,  # noqa: F401 - compatibility export.
)

logger = logging.getLogger(__name__)

# 沿途 POI 标注阈值（与 routes.py 保持一致的体验）
_ALONG_ROUTE_THRESHOLD_M = 100.0
_ALONG_ROUTE_LIMIT = 8
_ALONG_ROUTE_MIN_IMPORTANCE = 8.0

# 游览默认选点数量与总长上限
_TOUR_DEFAULT_MAX_POIS = 6
_TOUR_MAX_TOTAL_M = 6000.0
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


def _poi_dependencies():
    from agents.poi_tool_handlers import POIToolDependencies

    return POIToolDependencies(
        search_pois=search_pois,
        search_by_category=search_by_category,
        matches_activities=matches_activities,
        haversine=_haversine,
        online_dining_subcategories=_ONLINE_DINING_SUBCATEGORIES,
        local_merchant_subcategories=_LOCAL_MERCHANT_SUBCATEGORIES,
        endpoint_target_wgs=_endpoint_target_wgs,
        wgs84_to_gcj02=wgs84_to_gcj02,
        amap_poi=amap_poi,
        filter_reported_absent_provider_results=filter_reported_absent_provider_results,
        find_poi_ambiguous=find_poi_ambiguous,
        poi_public=_poi_public,
        data_version_for_graph=_data_version_for_graph,
        is_poi_catalog_query=is_poi_catalog_query,
        resolve_activity_query=resolve_activity_query,
        activity_subcategories=ACTIVITY_SUBCATEGORIES,
        infer_recommendation_subcategories=infer_recommendation_subcategories,
        query_has_explicit_poi_destination=_query_has_explicit_poi_destination,
        tool_find_reachable_places=_tool_find_reachable_places,
        search_poi_categories=_search_poi_categories,
        has_source_backed_record=has_source_backed_record,
        importance_score=importance_score,
        amap_live_lookup_enabled=_amap_live_lookup_enabled,
        live_merchant_match=_live_merchant_match,
    )


def _search_poi_categories(*args, **kwargs):
    from agents.poi_tool_handlers import _search_poi_categories
    return _search_poi_categories(*args, **kwargs, dependencies=_poi_dependencies())


_ONLINE_DINING_SUBCATEGORIES = {"restaurant", "fastfood", "coffee", "tea_drink"}


def _search_amap_dining_for_start(*args, **kwargs):
    from agents.poi_tool_handlers import _search_amap_dining_for_start
    return _search_amap_dining_for_start(*args, **kwargs, dependencies=_poi_dependencies())


def _diversify_candidate_categories(*args, **kwargs):
    from agents.poi_tool_handlers import _diversify_candidate_categories
    return _diversify_candidate_categories(*args, **kwargs, dependencies=_poi_dependencies())


def _amap_live_lookup_enabled(*args, **kwargs):
    from agents.poi_tool_handlers import _amap_live_lookup_enabled
    return _amap_live_lookup_enabled(*args, **kwargs)


_LOCAL_MERCHANT_SUBCATEGORIES = {"restaurant", "fastfood", "coffee", "tea_drink"}


def _live_merchant_match(*args, **kwargs):
    from agents.poi_tool_handlers import _live_merchant_match
    return _live_merchant_match(*args, **kwargs, dependencies=_poi_dependencies())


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
        return weather_mod.fetch_weather_snapshot()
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
        "providers": snap.get("providers", {}),
        "route_impact": snap.get("route_impact", {}),
        "attribution": snap.get("attribution", []),
    }


def _route_payload(G, route_result, start_name, end_name, mode):
    """compute_route 结果 → 前端/LLM 可用的路径包（坐标 GCJ-02）。"""
    response_started = time.perf_counter()
    return route_payload.build_route_payload(
        G,
        route_result,
        start_name,
        end_name,
        mode,
        dependencies=route_payload.RoutePayloadDependencies(
            environment_summary=path_environment_summary,
            path_to_coords=_path_to_coords,
            coords_to_public=_coords_wgs_to_gcj,
            build_steps=_build_steps_gcj,
            pois_along_route=_pois_along_route,
            normalize_timings=normalize_timings,
            speeds_kmh=MODE_SPEEDS_KMH,
        ),
        response_started=response_started,
    )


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
    from agents.multimodal_route_tools import _apply_multimodal_budget_fallback
    return _apply_multimodal_budget_fallback(
        graph, segments, fallback, detour_cap=detour_cap,
        dependencies=_multimodal_route_dependencies(),
    )


def _refresh_multimodal_composites(legs_payload):
    from agents.multimodal_route_tools import _refresh_multimodal_composites
    return _refresh_multimodal_composites(
        legs_payload, dependencies=_multimodal_route_dependencies(),
    )


# ===========================================================================
# 工具执行器
# ===========================================================================

def _tool_resolve_poi(*args, **kwargs):
    from agents.poi_tool_handlers import _tool_resolve_poi
    return _tool_resolve_poi(*args, **kwargs, dependencies=_poi_dependencies())


def _tool_search_poi_candidates(*args, **kwargs):
    from agents.poi_tool_handlers import _tool_search_poi_candidates
    return _tool_search_poi_candidates(*args, **kwargs, dependencies=_poi_dependencies())


def _reachability_dependencies():
    from agents.reachability_tools import ReachabilityDependencies

    return ReachabilityDependencies(
        mode_speeds_kmh=MODE_SPEEDS_KMH,
        infer_recommendation_subcategories=infer_recommendation_subcategories,
        resolve_activity_query=resolve_activity_query,
        activity_subcategories=ACTIVITY_SUBCATEGORIES,
        search_poi_categories=_search_poi_categories,
        has_source_backed_record=has_source_backed_record,
        online_dining_subcategories=_ONLINE_DINING_SUBCATEGORIES,
        search_amap_dining_for_start=_search_amap_dining_for_start,
        ensure_graph=_ensure_graph,
        get_routing_index=get_routing_index,
        resolve_endpoint=_resolve_endpoint,
        list_conditions=list_conditions,
        apply_conditions_to_graph=apply_conditions_to_graph,
        positive_budget=positive_budget,
        endpoint_access_evidence=_endpoint_access_evidence,
        gcj02_to_wgs84=gcj02_to_wgs84,
        get_nearest_node=get_nearest_node,
        get_node_coords=get_node_coords,
        haversine=_haversine,
        poi_public=_poi_public,
        diversify_candidate_categories=_diversify_candidate_categories,
        reachability_max_access_snap_m=_REACHABILITY_MAX_ACCESS_SNAP_M,
        data_version_for_graph=_data_version_for_graph,
        current_road_condition_version=current_road_condition_version,
    )


def _validate_reachability_budget(args, mode):
    from agents.reachability_tools import _validate_reachability_budget
    return _validate_reachability_budget(
        args, mode, dependencies=_reachability_dependencies(),
    )


def _prepare_reachability_candidates(args, context, start_ref, mode, max_distance):
    from agents.reachability_tools import _prepare_reachability_candidates
    return _prepare_reachability_candidates(
        args, context, start_ref, mode, max_distance,
        dependencies=_reachability_dependencies(),
    )


def _prepare_reachability_search(args, context, mode, start_ref):
    from agents.reachability_tools import _prepare_reachability_search
    return _prepare_reachability_search(
        args, context, mode, start_ref, dependencies=_reachability_dependencies(),
    )


def _tool_find_reachable_places(args, ctx):
    from agents.reachability_tools import _tool_find_reachable_places
    return _tool_find_reachable_places(
        args, ctx, dependencies=_reachability_dependencies(),
    )


def _tool_compare_routes(args, ctx):
    """Compare fixed strategy routes and a verified exact Pareto frontier."""
    return route_comparison.compare_routes(
        args,
        ctx,
        dependencies=route_comparison.RouteComparisonDependencies(
            prepare_route_context=_prepare_route_context,
            plan_route=_tool_plan_route,
            strategy_labels=_COMPARISON_STRATEGIES,
            data_version_for_graph=_data_version_for_graph,
            current_road_condition_version=route_state_module.current_road_condition_version,
        ),
    )


def _tool_get_place_details(*args, **kwargs):
    from agents.poi_tool_handlers import _tool_get_place_details
    return _tool_get_place_details(*args, **kwargs, dependencies=_poi_dependencies())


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
    """Freeze graph and environmental inputs once for a complete spatial run."""
    from spatial import live_traffic
    import config as app_config

    return route_snapshot.prepare_route_context(
        ctx,
        route_modes=route_modes,
        include_event_history=include_event_history,
        load_current_weather=load_current_weather,
        dependencies=route_snapshot.RouteSnapshotDependencies(
            ensure_graph=_ensure_graph,
            list_conditions=list_conditions,
            current_road_condition_version=current_road_condition_version,
            get_routing_index=get_routing_index,
            fetch_live_traffic=live_traffic.fetch_live_traffic,
            match_traffic_roads=live_traffic.match_traffic_roads,
            live_traffic_source_label=live_traffic.SOURCE_LABEL,
            live_traffic_condition_version=live_traffic.condition_version,
            weather_snapshot=_weather_snapshot,
            traffic_cache_ttl_seconds=lambda: app_config.AMAP_TRAFFIC_CACHE_TTL_SECONDS,
            logger=logger,
            now=time.time,
        ),
    )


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
    return audit_tool_route(
        graph,
        payload,
        context,
        ordered_nodes,
        kind,
        dependencies=ToolRouteAuditDependencies(
            route_variant=_route_variant,
            duration_snapshot=_duration_snapshot,
            verify_route_result=verify_route_result,
            verify_ordered_route_result=verify_ordered_route_result,
            verify_display_geometry=verify_display_geometry,
            verification_failure_message=_verification_failure_message,
            merge_display_geometry_check=_merge_display_geometry_check,
        ),
    )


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
        "travel_mode": args.get("mode") or "walk",
        "status": ("adopted_evidence_found" if adopted else
                   "unverified_clues_found" if pending else "no_matching_clues"),
        "clues": clues,
        "adopted_clue_count": len(adopted),
        "unverified_clue_count": len(pending),
        "query_message": result.get("message", ""),
        "route_effect": "仅已采纳且在计划经过时刻有效的事件会影响路线；待复核线索不改变通行状态。",
    }
    attempted_sources = _scene_collection_sources_attempted(context, keyword)
    evidence["attempted_sources"] = attempted_sources
    evidence["public_collection_attempted"] = bool(attempted_sources)
    fact_sources = {}
    for clue in clues:
        if not isinstance(clue, dict):
            continue
        for fact in clue.get("route_fact_presence") or []:
            if isinstance(fact, str):
                fact_sources.setdefault(fact, []).append({
                    "clue_id": clue.get("clue_id"),
                    "status": clue.get("status"),
                    "source_label": clue.get("source_label"),
                })
    evidence["observed_route_facts"] = sorted(fact_sources)
    evidence["route_fact_sources"] = fact_sources
    document_lineages = {
        clue.get("source_lineage_id") for clue in clues
        if isinstance(clue, dict)
        and "source_material" in (clue.get("route_fact_presence") or [])
        and isinstance(clue.get("source_lineage_id"), str)
        and clue["source_lineage_id"]
    }
    if len(document_lineages) >= 2:
        evidence["observed_route_facts"].append("additional_source_material")
        evidence["observed_route_facts"].sort()
        fact_sources["additional_source_material"] = [{
            "source_lineage_count": len(document_lineages),
            "independence_verified": False,
        }]
    required_facts = set(ROUTE_SCENE_REQUIRED_FACTS)
    has_pending_document = any(
        isinstance(clue, dict)
        and clue.get("status") in {"pending", "reviewing"}
        and "source_material" in (clue.get("route_fact_presence") or [])
        for clue in clues
    )
    if has_pending_document:
        required_facts.add("additional_source_material")
    evidence["required_route_facts"] = sorted(required_facts)
    evidence["missing_route_facts"] = sorted(required_facts - set(evidence["observed_route_facts"]))
    evidence["fact_presence_note"] = (
        "字段存在只表示线索记录中有相应结构化内容，不代表内容已核实或可直接影响路线；"
        "不同来源记录也不自动证明相互独立。"
    )
    if isinstance(ctx, dict):
        ctx["_route_scene_evidence_query"] = evidence
    return None, evidence


ROUTE_SCENE_REQUIRED_FACTS = frozenset({
    "source_material", "road_binding", "event_state", "validity", "direction",
    "affected_mode",
})


def _route_scene_source_candidates():
    return [
        {
            "source_id": "public_web_search",
            "lineage_id": "public_web_search",
            "capabilities": ["source_material", "additional_source_material"],
            "max_latency_s": 8.0,
            "independence_status": "unknown",
        },
        {
            "source_id": "whu_public_notice_search",
            "lineage_id": "whu_public_notice_search",
            "capabilities": ["source_material", "validity", "additional_source_material"],
            "max_latency_s": 8.0,
            "independence_status": "unknown",
        },
        {
            "source_id": "official_notice_submission",
            "capabilities": ["source_material", "event_state", "validity",
                             "direction", "affected_mode"],
            "available": False,
            "unavailable_reason": "requires_user_supplied_notice_text_or_media",
            "manual_input": {
                "audience": "user",
                "tool": "collect_road_clues",
                "source": "official_notice",
                "prompt": "可提供至少十个字的校方通知原文，并指出涉及的道路；如有公开链接也请一并提供。登记后仍需人工核对。",
                "route_effect": "pending_until_human_review",
            },
        },
        {
            "source_id": "management_registry",
            "capabilities": ["source_material", "event_state", "validity",
                             "direction", "affected_mode"],
            "available": False,
            "unavailable_reason": "requires_admin_submitted_record",
            "manual_input": {
                "audience": "administrator",
                "tool": "management_registry",
                "prompt": "管理员可登记校内管理记录并提交原始材料。",
                "route_effect": "registered_for_review",
            },
        },
        {
            "source_id": "vision_submission",
            "capabilities": ["source_material", "road_binding", "event_state"],
            "available": False,
            "unavailable_reason": "requires_submitted_media_and_reviewable_vision_job",
        },
        {
            "source_id": "field_report_submission",
            "capabilities": ["source_material", "road_binding", "event_state", "direction",
                             "affected_mode"],
            "available": False,
            "unavailable_reason": "requires_user_supplied_location_and_description",
            "manual_input": {
                "audience": "user",
                "tool": "report_field_clue",
                "prompt": (
                    "可补充道路或附近位置、现场看到的情况；知道的话再写观察时间、影响方向和出行方式，"
                    "也可附照片。"
                ),
                "route_effect": "registered_pending_no_route_change",
            },
        },
    ]


def _schedule_route_scene_source(evidence: dict):
    from agents.scene_source_scheduler import choose_next_source
    from agents.deadline import current_deadline

    deadline = current_deadline()
    remaining_time_s = 8.0 if deadline is None else max(0.0, deadline - time.monotonic())
    required_facts = set(ROUTE_SCENE_REQUIRED_FACTS)
    if evidence.get("unverified_clue_count") and "source_material" in (
            evidence.get("observed_route_facts") or []):
        required_facts.add("additional_source_material")
    schedule = choose_next_source(
        required_facts=required_facts,
        known_facts=evidence.get("observed_route_facts") or [],
        candidates=_route_scene_source_candidates(),
        mode=evidence.get("travel_mode") or "walk",
        remaining_time_s=remaining_time_s,
        remaining_queries=1,
        attempted_lineage_ids=evidence.get("attempted_sources") or [],
    )
    evidence["source_query_schedule"] = schedule
    return schedule


def _route_scene_source_query_response(evidence: dict, schedule: dict):
    source_args = {
        "public_web_search": "web",
        "whu_public_notice_search": "whu_public_notice",
    }
    source = source_args.get(schedule.get("source_id"))
    if source is None:
        return None
    keyword = evidence["keyword"]
    source_label = "公开网页" if source == "web" else "武汉大学公开通知"
    if evidence.get("unverified_clue_count"):
        summary = (
            f"“{keyword}”已有 {evidence['unverified_clue_count']} 条待核实线索，"
            f"继续查{source_label}交叉补充来源和时间信息。"
        )
    else:
        summary = (
            f"本地线索库没有找到“{keyword}”的可用记录。"
            f"先查{source_label}补充道路、事件和时间线索。"
        )
    return {
        "decision_status": "evidence_query_needed",
        "message": (
            summary + "方向与出行方式仍需核对，"
            "搜索结果会登记为待复核线索，不会直接改变路线。"
        ),
        "scene_evidence_query": evidence,
        "next_action": {
            "tool": "collect_road_clues",
            "arguments": {"source": source, "query": keyword, "place": keyword},
            "schedule": schedule,
        },
        "decision_policy": {
            "method": "route_fact_gap_source_scheduling_v1",
            "decision_basis": "route_scene_evidence_gap",
            "ranking_rule": schedule["ranking_rule"],
            "probability_model_used": False,
        },
    }


def _scene_evidence_clarification(evidence: dict):
    schedule = None
    if evidence.get("unverified_clue_count"):
        schedule = _schedule_route_scene_source(evidence)
        if schedule["status"] == "scheduled":
            return _route_scene_source_query_response(evidence, schedule), None
        question = (
            f"“{evidence['keyword']}”目前只有待核实线索，不能按已封路处理。"
            "要先按已核实路况规划，还是等道路情况核实后再规划？"
        )
        options = ["先按已核实路况规划", "等核实后再规划"]
        basis = "unverified_scene_evidence"
    elif evidence.get("status") == "no_matching_clues":
        keyword = evidence["keyword"]
        schedule = _schedule_route_scene_source(evidence)
        if schedule["status"] == "scheduled":
            return _route_scene_source_query_response(evidence, schedule), None
        question = (
            f"本地线索和当前可自动查询的公开来源都没有找到“{keyword}”的可用记录。"
            "要先按当前已核实路况规划，还是等补充可靠信息后再规划？"
        )
        options = ["先按已核实路况规划", "等补充可靠信息后再规划"]
        basis = ("public_scene_evidence_unavailable"
                 if evidence.get("public_collection_attempted")
                 else "no_eligible_source_for_missing_route_facts")
    else:
        question = (
            f"目前没有查到“{evidence['keyword']}”的已采纳或待核实线索。"
            "要先按当前已核实路况规划，还是先补充道路信息？"
        )
        options = ["按当前已核实路况规划", "补充道路信息后再规划"]
        basis = "scene_evidence_unavailable"
    manual_options = (schedule or {}).get("manual_input_options") or []
    manual_request = None
    if manual_options:
        manual_message = (
            "当前没有可继续的自动公开来源。你也可以补充通知原文或现场材料；现场描述请尽量说明道路或附近位置、"
            "观察到的情况、时间、方向和受影响的出行方式。材料会先登记为待核线索，"
            "需人工核对后才能成为路线约束，不会因为提交材料就自动改路线。"
        )
        question += " " + manual_message
        manual_request = {
            "status": "waiting_for_user_material",
            "review_required": True,
            "route_impact_before_review": False,
            "message": manual_message,
            "options": manual_options,
        }
    response = {
        "decision_status": "clarification_needed",
        "message": question,
        "scene_evidence_query": evidence,
        "decision_policy": {"method": "query_before_clarification", "decision_basis": basis},
    }
    if manual_request is not None:
        response["manual_evidence_request"] = manual_request
        response["decision_policy"]["manual_review_required"] = True
    return (response, {"clarify": {
        "question": question, "options": options,
        "slot": "road_scene_evidence", "decision_basis": basis,
    }})


def _scene_collection_attempted(ctx: dict | None, keyword: str) -> bool:
    if not isinstance(ctx, dict):
        return False
    key = _normalize_clue_place(keyword)
    attempts = ctx.get("_route_scene_collection_attempts") or []
    return bool(key and key in attempts)


def _scene_collection_sources_attempted(ctx: dict | None, keyword: str) -> list[str]:
    if not isinstance(ctx, dict):
        return []
    key = _normalize_clue_place(keyword)
    attempts = ctx.get("_route_scene_collection_source_attempts") or {}
    if not key or not isinstance(attempts, dict):
        return []
    sources = attempts.get(key) or []
    return sorted({source for source in sources if isinstance(source, str)})


def _compute_route_with_condition_snapshot(compute_fn, context: dict, kwargs: dict):
    """Keep the last attempted temporal snapshot available on fail-closed paths."""
    context["_route_conditions_snapshot"] = kwargs.get("road_conditions") or []
    return compute_fn(**kwargs)


def _conditional_prefix_durations(routes_by_label, contexts_by_label):
    from agents.conditional_route_metrics import (
        ConditionalRouteMetricDependencies,
        conditional_prefix_durations,
    )
    return conditional_prefix_durations(
        routes_by_label,
        contexts_by_label,
        dependencies=ConditionalRouteMetricDependencies(
            get_routing_index=get_routing_index,
            temporal_routing=temporal_routing,
        ),
    )

def _conditional_prefix_distance_m(routes_by_label, contexts_by_label):
    from agents.conditional_route_metrics import (
        ConditionalRouteMetricDependencies,
        conditional_prefix_distance_m,
    )
    return conditional_prefix_distance_m(
        routes_by_label,
        contexts_by_label,
        dependencies=ConditionalRouteMetricDependencies(
            get_routing_index=get_routing_index,
            temporal_routing=temporal_routing,
        ),
    )

def _conditional_route_option(route):
    from agents.conditional_route_metrics import conditional_route_option
    return conditional_route_option(route)

def _tool_plan_route_scenarios(args: dict, ctx: dict | None):
    from agents.route_scenario_handler import (
        RouteScenarioDependencies,
        plan_route_scenarios,
    )
    return plan_route_scenarios(
        args,
        ctx,
        dependencies=RouteScenarioDependencies(
            conditional_prefix_distance_m=_conditional_prefix_distance_m,
            conditional_prefix_durations=_conditional_prefix_durations,
            conditional_route_option=_conditional_route_option,
            ensure_graph=_ensure_graph,
            prepare_route_context=_prepare_route_context,
            query_scene_evidence=_query_scene_evidence,
            scene_collection_attempted=_scene_collection_attempted,
            scene_evidence_clarification=_scene_evidence_clarification,
            tool_plan_route=_tool_plan_route,
            get_routing_index=get_routing_index,
        ),
    )

def _tool_plan_route(args, ctx):
    from agents.direct_route_handler import DirectRouteDependencies, plan_route
    return plan_route(
        args,
        ctx,
        dependencies=DirectRouteDependencies(
            BudgetSearchIncomplete=BudgetSearchIncomplete,
            RouteNoPathError=RouteNoPathError,
            _MAX_ENDPOINT_ACCESS_SNAP_M=_MAX_ENDPOINT_ACCESS_SNAP_M,
            _annotate_live_traffic_route_effects=_annotate_live_traffic_route_effects,
            _attach_route_state=_attach_route_state,
            _audit_tool_route=_audit_tool_route,
            _compute_route_with_condition_snapshot=_compute_route_with_condition_snapshot,
            _data_version_for_graph=_data_version_for_graph,
            _endpoint_access_evidence=_endpoint_access_evidence,
            _plan_common=_plan_common,
            _prepare_route_context=_prepare_route_context,
            _query_scene_evidence=_query_scene_evidence,
            _resolve_endpoint=_resolve_endpoint,
            _route_payload=_route_payload,
            _scene_collection_attempted=_scene_collection_attempted,
            _scene_evidence_clarification=_scene_evidence_clarification,
            _strategy_for_args=_strategy_for_args,
            _tool_plan_route_scenarios=_tool_plan_route_scenarios,
            active_condition_overview=active_condition_overview,
            compute_route=compute_route,
            current_road_condition_version=current_road_condition_version,
            find_poi_ambiguous=find_poi_ambiguous,
            normalize_timings=normalize_timings,
            route_condition_notices=route_condition_notices,
            route_reuse_module=route_reuse_module,
            temporal_routing=temporal_routing,
        ),
    )



def _via_route_dependencies():
    from agents.via_route_handler import ViaRouteDependencies
    return ViaRouteDependencies(
        ACTIVITY_LABELS=ACTIVITY_LABELS,
        ACTIVITY_SUBCATEGORIES=ACTIVITY_SUBCATEGORIES,
        BudgetSearchIncomplete=BudgetSearchIncomplete,
        RoadConditionsUnavailableError=RoadConditionsUnavailableError,
        _MAX_ENDPOINT_ACCESS_SNAP_M=_MAX_ENDPOINT_ACCESS_SNAP_M,
        _annotate_live_traffic_route_effects=_annotate_live_traffic_route_effects,
        _apply_ordered_budget_fallback=_apply_ordered_budget_fallback,
        _attach_route_state=_attach_route_state,
        _audit_tool_route=_audit_tool_route,
        _endpoint_access_evidence=_endpoint_access_evidence,
        _merge_leg_steps=_merge_leg_steps,
        _plan_common=_plan_common,
        _poi_public=_poi_public,
        _prepare_route_context=_prepare_route_context,
        _resolve_endpoint=_resolve_endpoint,
        _route_payload=_route_payload,
        _search_poi_categories=_search_poi_categories,
        _snap_evidence_for_wgs=_snap_evidence_for_wgs,
        _snap_wgs_to_network=_snap_wgs_to_network,
        _strategy_for_args=_strategy_for_args,
        apply_conditions_to_graph=apply_conditions_to_graph,
        compute_budgeted_ordered_route=compute_budgeted_ordered_route,
        compute_route=compute_route,
        find_poi_ambiguous=find_poi_ambiguous,
        gcj02_to_wgs84=gcj02_to_wgs84,
        load_pois=load_pois,
        max_via_points=_MAX_VIA_POINTS,
        positive_budget=positive_budget,
        rank_via_candidates=rank_via_candidates,
        route_condition_notices=route_condition_notices,
    )


def _normalize_via_route_request(args):
    from agents.via_route_handler import _normalize_via_route_request
    return _normalize_via_route_request(args, dependencies=_via_route_dependencies())


def _resolve_ordered_via_entries(requested_points, G_mode, mode):
    from agents.via_route_handler import _resolve_ordered_via_entries
    return _resolve_ordered_via_entries(
        requested_points, G_mode, mode, dependencies=_via_route_dependencies(),
    )


def _resolve_coordinate_via_entry(via_coord, G_mode):
    from agents.via_route_handler import _resolve_coordinate_via_entry
    return _resolve_coordinate_via_entry(via_coord, G_mode, dependencies=_via_route_dependencies())


def _resolve_named_via_entry(via_name, G_mode, mode):
    from agents.via_route_handler import _resolve_named_via_entry
    return _resolve_named_via_entry(via_name, G_mode, mode, dependencies=_via_route_dependencies())


def _select_category_via_entry(via_activity, via_sub, args, context, G_mode, mode, start_node, end_node):
    from agents.via_route_handler import _select_category_via_entry
    return _select_category_via_entry(
        via_activity, via_sub, args, context, G_mode, mode, start_node, end_node,
        dependencies=_via_route_dependencies(),
    )


def _resolve_via_route_entries(args, context, G_mode, mode, start_node, end_node):
    from agents.via_route_handler import _resolve_via_route_entries
    return _resolve_via_route_entries(
        args, context, G_mode, mode, start_node, end_node,
        dependencies=_via_route_dependencies(),
    )


def _tool_plan_via_route(args, ctx):
    from agents.via_route_handler import _tool_plan_via_route
    return _tool_plan_via_route(args, ctx, dependencies=_via_route_dependencies())


def _tool_plan_itinerary(args, ctx):
    from agents.itinerary_tool_handlers import ItineraryDependencies, _tool_plan_itinerary

    return _tool_plan_itinerary(
        args,
        ctx,
        dependencies=ItineraryDependencies(
            ordered_via_request=ordered_via_request,
            max_via_points=_MAX_VIA_POINTS,
            plan_via_route=_tool_plan_via_route,
            estimate_duration_min=estimate_duration_min,
            positive_budget=positive_budget,
        ),
    )


def _multimodal_route_dependencies():
    from agents.multimodal_route_tools import MultimodalRouteDependencies
    return MultimodalRouteDependencies(
        BudgetSearchIncomplete=BudgetSearchIncomplete,
        _MAX_ENDPOINT_ACCESS_SNAP_M=_MAX_ENDPOINT_ACCESS_SNAP_M,
        _annotate_live_traffic_route_effects=_annotate_live_traffic_route_effects,
        _attach_route_state=_attach_route_state,
        _audit_segment_geometry=_audit_segment_geometry,
        _build_steps_gcj=_build_steps_gcj,
        _coords_wgs_to_gcj=_coords_wgs_to_gcj,
        _duration_snapshot=_duration_snapshot,
        _endpoint_access_evidence=_endpoint_access_evidence,
        _merge_display_geometry_check=_merge_display_geometry_check,
        _merge_leg_steps=_merge_leg_steps,
        _path_to_coords=_path_to_coords,
        _pois_along_route=_pois_along_route,
        _prepare_route_context=_prepare_route_context,
        _resolve_endpoint=_resolve_endpoint,
        _route_payload=_route_payload,
        _snap_evidence_for_wgs=_snap_evidence_for_wgs,
        _snap_wgs_to_network=_snap_wgs_to_network,
        _strategy_for_args=_strategy_for_args,
        _unverified_transfer_gap_m=_unverified_transfer_gap_m,
        _verification_failure_message=_verification_failure_message,
        compute_budgeted_multimodal_route=compute_budgeted_multimodal_route,
        compute_route=compute_route,
        compute_via_route=compute_via_route,
        get_node_coords=get_node_coords,
        get_routing_index=get_routing_index,
        path_environment_summary=path_environment_summary,
        positive_budget=positive_budget,
        route_condition_notices=route_condition_notices,
        verify_segmented_route_result=verify_segmented_route_result,
    )


def _plan_multimodal_leg(args, context, *, start_ref, end_ref, mode, weather_info, index, total):
    from agents.multimodal_route_tools import _plan_multimodal_leg
    return _plan_multimodal_leg(
        args, context, start_ref=start_ref, end_ref=end_ref, mode=mode,
        weather_info=weather_info, index=index, total=total,
        dependencies=_multimodal_route_dependencies(),
    )


def _tool_plan_multimodal_route(args, ctx):
    from agents.multimodal_route_tools import _tool_plan_multimodal_route
    return _tool_plan_multimodal_route(
        args, ctx, dependencies=_multimodal_route_dependencies(),
    )


def _tour_clause_is_negated(text, position):
    from agents.tour_tool_handlers import _tour_clause_is_negated
    return _tour_clause_is_negated(text, position)


def _tour_dependencies():
    from agents.tour_tool_handlers import TourDependencies

    return TourDependencies(
        find_poi_ambiguous=find_poi_ambiguous,
        prepare_route_context=_prepare_route_context,
        plan_common=_plan_common,
        tour_default_max_pois=_TOUR_DEFAULT_MAX_POIS,
        infer_excluded_tour_poi_names=_infer_excluded_tour_poi_names,
        infer_explicit_tour_poi_names=_infer_explicit_tour_poi_names,
        search_by_category=search_by_category,
        importance_score=importance_score,
        resolve_endpoint=_resolve_endpoint,
        endpoint_access_evidence=_endpoint_access_evidence,
        gcj02_to_wgs84=gcj02_to_wgs84,
        snap_wgs_to_network=_snap_wgs_to_network,
        strategy_for_args=_strategy_for_args,
        compute_tour_route=compute_tour_route,
        tour_max_total_m=_TOUR_MAX_TOTAL_M,
        positive_budget=positive_budget,
        compute_budgeted_ordered_route=compute_budgeted_ordered_route,
        budget_search_incomplete_type=BudgetSearchIncomplete,
        apply_ordered_budget_fallback=_apply_ordered_budget_fallback,
        route_payload=_route_payload,
        poi_public=_poi_public,
        merge_leg_steps=_merge_leg_steps,
        max_endpoint_access_snap_m=_MAX_ENDPOINT_ACCESS_SNAP_M,
        attach_route_state=_attach_route_state,
        audit_tool_tour=_audit_tool_tour,
        route_condition_notices=route_condition_notices,
        annotate_live_traffic_route_effects=_annotate_live_traffic_route_effects,
    )


def _infer_excluded_tour_poi_names(query):
    from agents.tour_tool_handlers import _infer_excluded_tour_poi_names
    return _infer_excluded_tour_poi_names(query, dependencies=_tour_dependencies())


def _infer_explicit_tour_poi_names(query):
    from agents.tour_tool_handlers import _infer_explicit_tour_poi_names
    return _infer_explicit_tour_poi_names(query, dependencies=_tour_dependencies())


def _tool_plan_tour(args, ctx):
    from agents.tour_tool_handlers import _tool_plan_tour
    return _tool_plan_tour(args, ctx, dependencies=_tour_dependencies())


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
    return road_condition_tool.list_road_conditions(
        dependencies=road_condition_tool.RoadConditionToolDependencies(
            list_conditions=list_conditions,
            unavailable_error=RoadConditionsUnavailableError,
            condition_labels=CONDITION_LABELS,
        ),
    )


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


def _tool_report_field_clue(args, ctx):
    return _report_field_clue(args, ctx, ensure_graph=_ensure_graph)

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
            source_id_by_tool_source = {
                "web": "public_web_search",
                "whu_public_notice": "whu_public_notice_search",
            }
            requested_source = str(args.get("source") or "web").strip()
            source_id = source_id_by_tool_source.get(requested_source)
            if source_id:
                query = args.get("query") or args.get("place") or args.get("url")
                key = _normalize_clue_place(query)
                attempts = ctx.get("_route_scene_collection_attempts")
                if not isinstance(attempts, list):
                    attempts = []
                    ctx["_route_scene_collection_attempts"] = attempts
                if key and key not in attempts:
                    attempts.append(key)
                    del attempts[:-20]
                source_attempts = ctx.get("_route_scene_collection_source_attempts")
                if not isinstance(source_attempts, dict):
                    source_attempts = {}
                    ctx["_route_scene_collection_source_attempts"] = source_attempts
                if key:
                    attempted_for_key = source_attempts.get(key)
                    if not isinstance(attempted_for_key, list):
                        attempted_for_key = []
                        source_attempts[key] = attempted_for_key
                    if source_id not in attempted_for_key:
                        attempted_for_key.append(source_id)
                    for old_key in list(source_attempts)[:-20]:
                        source_attempts.pop(old_key, None)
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
