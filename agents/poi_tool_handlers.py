"""POI lookup, candidate search and place detail tool handlers."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class POIToolDependencies:
    """Services used by POI search and lookup tools."""

    search_pois: Callable[..., list[dict]]
    search_by_category: Callable[..., list[dict]]
    matches_activities: Callable[[dict, list[str]], bool]
    haversine: Callable[[float, float, float, float], float]
    online_dining_subcategories: set[str]
    local_merchant_subcategories: set[str]
    endpoint_target_wgs: Callable[..., tuple[Any, Any, Any, Any]]
    wgs84_to_gcj02: Callable[[float, float], tuple[float, float]]
    amap_poi: Any
    filter_reported_absent_provider_results: Callable[[list[dict]], list[dict]]
    find_poi_ambiguous: Callable[[str], tuple[Any, list[dict]]]
    poi_public: Callable[..., dict]
    data_version_for_graph: Callable[[Any], str]
    is_poi_catalog_query: Callable[[str], bool]
    resolve_activity_query: Callable[[str], dict | None]
    activity_subcategories: dict[str, list[str]]
    infer_recommendation_subcategories: Callable[[str], list[str] | None]
    query_has_explicit_poi_destination: Callable[[str], bool]
    tool_find_reachable_places: Callable[[dict, dict], tuple[dict, Any]]
    search_poi_categories: Callable[..., list[dict]]
    has_source_backed_record: Callable[[dict], bool]
    importance_score: Callable[[dict], float]
    amap_live_lookup_enabled: Callable[[], bool]
    live_merchant_match: Callable[..., Any]


def _search_poi_categories(subcategories: list[str] | None, poi_type: str | None,
                           keyword: str, season: str | None,
                           include_minor: bool, activities: list[str] | None = None, *, dependencies: POIToolDependencies) -> list[dict]:
    """先完整检索所有目标类别，再做跨类别去重；不受热度截断影响。"""
    categories = list(dict.fromkeys(str(item) for item in (subcategories or []) if item))
    if categories:
        records = []
        for category in categories:
            found = (dependencies.search_pois(keyword, poi_type=poi_type, season=season,
                                 subcategory=category, include_minor=include_minor, limit=2000)
                     if keyword else
                     dependencies.search_by_category(subcategory=category, poi_type=poi_type,
                                        season=season, include_minor=include_minor, limit=2000))
            records.extend(found)
    elif keyword:
        records = dependencies.search_pois(keyword, poi_type=poi_type, season=season,
                              include_minor=include_minor, limit=2000)
    else:
        records = dependencies.search_by_category(poi_type=poi_type, season=season,
                                     include_minor=include_minor, limit=2000)

    if activities:
        records = [poi for poi in records if dependencies.matches_activities(poi, activities)]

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
                duplicate = not (has_coords and old_has_coords) or dependencies.haversine(lat, lng, old_lat, old_lng) <= 15
            elif common_tokens and has_coords and old_has_coords:
                duplicate = dependencies.haversine(lat, lng, old_lat, old_lng) <= 15
            if duplicate:
                break
        if duplicate:
            continue
        unique.append(poi)
    return unique

def _search_amap_dining_for_start(start_ref: dict, mode: str,
                                  subcategories: list[str] | None,
                                  *, radius_m: int = 1000, dependencies: POIToolDependencies) -> dict:
    """Fetch only the currently requested merchant categories around a server-resolved anchor."""
    requested = set(subcategories or []) & dependencies.online_dining_subcategories
    if not requested:
        return {"status": "not_requested", "candidates": []}
    lng_wgs, lat_wgs, _name, error = dependencies.endpoint_target_wgs(start_ref, mode)
    if error or lng_wgs is None or lat_wgs is None:
        return {"status": "center_unavailable", "candidates": []}
    lng_gcj, lat_gcj = dependencies.wgs84_to_gcj02(float(lng_wgs), float(lat_wgs))
    radius = max(100, min(int(radius_m), 5000))
    result = dependencies.amap_poi.search_nearby(
        {"lng": lng_gcj, "lat": lat_gcj}, radius_m=radius, pages=3,
    )
    if not isinstance(result, dict) or result.get("status") != "ok":
        return {**(result if isinstance(result, dict) else {}),
                "status": (result or {}).get("status") if isinstance(result, dict) else "provider_error",
                "candidates": []}
    rows = [row for row in result.get("candidates", [])
            if isinstance(row, dict) and row.get("subcategory") in requested]
    rows = dependencies.filter_reported_absent_provider_results(rows)
    return {**result, "candidates": rows, "count": len(rows),
            "has_more": bool(result.get("has_more"))}

def _diversify_candidate_categories(candidates: list[dict], subcategories: list[str] | None,
                                   *, distance_first: bool = False, dependencies: POIToolDependencies) -> list[dict]:
    """Balance an unspecified meal shortlist across categories while keeping each category near-first."""
    ordered = sorted(candidates, key=lambda row: (
        float(row.get("network_distance_m", row.get("distance_m", float("inf")))),
        str(row.get("name") or ""),
    ))
    if distance_first:
        return ordered
    categories = list(dict.fromkeys(
        value for value in (subcategories or []) if value in dependencies.online_dining_subcategories | {"canteen"}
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

def _live_merchant_match(name: str, known: dict | None = None, *, dependencies: POIToolDependencies):
    """Refresh a legacy merchant name against AMap without trusting its old pin."""
    rows = []
    direct = dependencies.amap_poi.lookup(name, known=None)
    if direct:
        rows.append(direct)
    if known:
        center = known.get("coordinates") or {
            "lng": known.get("lon"), "lat": known.get("lat"),
        }
        nearby = dependencies.amap_poi.search_nearby(
            center, keywords=name, radius_m=1000, pages=2,
        ) if center.get("lng") is not None and center.get("lat") is not None else {}
        rows.extend(nearby.get("candidates") or [])
    unique = {row.get("id"): row for row in rows if row and row.get("id")}
    matches = dependencies.filter_reported_absent_provider_results(list(unique.values()))
    if known:
        return dependencies.amap_poi.choose_match(name, matches, known=None)
    return dependencies.amap_poi.choose_match(name, matches)

def _tool_resolve_poi(args, ctx, *, dependencies: POIToolDependencies):
    poi, alts = dependencies.find_poi_ambiguous(args.get("name", ""))
    if poi:
        if dependencies.amap_live_lookup_enabled() and poi.get("subcategory") in dependencies.local_merchant_subcategories:
            provider_poi = dependencies.live_merchant_match(poi.get("name") or args.get("name", ""), known=poi)
            if provider_poi is None:
                return {"found": False, "online_lookup_status": "unavailable",
                        "message": "本地旧商户位置不作为导航依据，在线核验暂不可用，请重试。"}, None
            provider_poi.update({"poi_id": provider_poi.get("id"), "source": "amap_online"})
            return {"found": True, "poi": dependencies.poi_public(provider_poi, with_provenance=True),
                    "online_lookup_status": "ok"}, None
        return {"found": True, "poi": dependencies.poi_public(poi, with_provenance=True)}, None
    return {
        "found": False,
        "message": f"校内没找到「{args.get('name', '')}」",
        "candidates": [dependencies.poi_public(a, with_coords=False) for a in (alts or [])][:5],
    }, None

def _tool_search_poi_candidates(args, ctx, *, dependencies: POIToolDependencies):
    context = dict(ctx) if isinstance(ctx, dict) else {}
    if context.get("_model_dialogue") is True:
        from agents.discovery import search_places_for_dialogue
        return search_places_for_dialogue(args, context)
    query = str(context.get("query") or "")
    is_catalog = dependencies.is_poi_catalog_query(query)
    default_limit = 4 if args.get("start") or args.get("near_poi") else 20 if is_catalog else 10
    limit = max(1, min(int(args.get("limit", default_limit) or default_limit), 20))
    include_minor = bool(args.get("include_minor", True))
    raw_subcategories = args.get("subcategories")
    subcategories = ([str(item) for item in raw_subcategories if item]
                     if isinstance(raw_subcategories, list) else [])
    subcategory = args.get("subcategory")
    if not subcategories and subcategory:
        subcategories = [subcategory]
    activity_request = dependencies.resolve_activity_query(query)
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
            for category in dependencies.activity_subcategories.get(activity, ())
        ))
    inferred = dependencies.infer_recommendation_subcategories(query)
    if inferred and not activities:
        subcategories = inferred
    poi_type = args.get("poi_type")
    keyword = (args.get("keyword") or "").strip()
    season = args.get("season")

    start_ref = args.get("start")
    near_name = (args.get("near_poi") or "").strip()
    if near_name and not start_ref:
        near_poi, alternatives = dependencies.find_poi_ambiguous(near_name)
        if near_poi is None:
            return {"error": "poi_not_found", "message": f"无法确认附近起点「{near_name}」",
                    "alternatives": [dependencies.poi_public(item, with_coords=False) for item in alternatives]}, None
        start_ref = {"name": near_poi["name"], "type": "poi"}

    needs_origin = bool(subcategories or activities or inferred) and not is_catalog
    if (needs_origin and not start_ref and not near_name
            and not dependencies.query_has_explicit_poi_destination(query)):
        question = "你从哪里出发？可以在地图上点起点，或告诉我所在的地点，我再按路网距离推荐。"
        return {"question": question, "options": ["地图上选起点", "告诉我所在地点"]}, {
            "clarify": {"question": question, "options": ["地图上选起点", "告诉我所在地点"]}
        }

    if not start_ref and not near_name and set(subcategories) & dependencies.online_dining_subcategories:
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
                1000 if set(subcategories) & (set(dependencies.online_dining_subcategories) | {"canteen"}) else 10000
            ),
            "limit": limit,
        }
        result, artifact = dependencies.tool_find_reachable_places(reachable_args, context)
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

    results = dependencies.search_poi_categories(
        subcategories or None, poi_type, keyword, season, include_minor, activities=activities,
    )
    results = [poi for poi in results if dependencies.has_source_backed_record(poi)]
    results.sort(key=dependencies.importance_score, reverse=True)
    total_count = len(results)
    results = results[:limit]
    if not results:
        return {"candidates": [], "message": "本地目录中没有可核对来源的匹配地点；这不代表校园里不存在。"}, None

    candidates = [dependencies.poi_public(p, with_provenance=True) for p in results]
    return {
        "candidates": candidates,
        "count": len(candidates),
        "total_count": total_count,
        "has_more": total_count > len(candidates),
    }, {"candidates": candidates}

def _tool_get_place_details(args, ctx, *, dependencies: POIToolDependencies):
    requested = str(args.get("name") or "").strip()
    poi, alternatives = dependencies.find_poi_ambiguous(requested)
    if not poi:
        return {
            "found": False,
            "requested_name": requested,
            "source_status": "not_found_in_current_campus_master",
            "message": "当前校园地点主数据没有匹配到该名称；这不等于现实中该地点不存在。可核对别名或补充地点资料。",
            "candidates": [dependencies.poi_public(item, with_coords=False) for item in (alternatives or [])[:5]],
            "opening_hours": "unknown",
            "accessibility": "unknown",
            "data_version": dependencies.data_version_for_graph(None),
        }, None

    place = dependencies.poi_public(poi, with_provenance=True)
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
        "data_version": dependencies.data_version_for_graph(None),
    })
    if place.get("lng") is None:
        place["lng"] = poi.get("lon", coordinates.get("lng"))
    if place.get("lat") is None:
        place["lat"] = poi.get("lat", coordinates.get("lat"))
    return {"found": True, "place": place}, None
