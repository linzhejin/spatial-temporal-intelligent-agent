"""Verified continuation from a completed first route into later places."""

import math
import re
from copy import deepcopy
from collections.abc import Callable

from agents import tools as agent_tools
from agents.place_request import (
    _candidate_snapshot_rows,
    _ordered_candidate_tail,
    _place_candidate_limit,
    _place_candidate_radius_m,
    _place_request_state,
)


def verified_continuation_start(
    prefix: str,
    full_query: str,
    route: dict,
    coord_start: dict | None,
    coord_end: dict | None,
    travel_mode: str | None,
    *,
    explicit_start_name: Callable[[str], str | None],
) -> tuple[dict, dict, dict, str]:
    """Resolve the first leg only when it agrees with the requested endpoints."""
    from agents.parser import detect_travel_mode
    from agents.route_state import validate_route_state
    from agents.state_models import HardConstraints

    if not isinstance(route, dict) or (route.get("route_verification") or {}).get("status") != "pass":
        raise ValueError("首段路线尚未独立核验")
    state = validate_route_state(route.get("route_state"))
    if state["route_kind"] not in {"direct", "via"} or not route.get("recommended_edge_ids"):
        raise ValueError("首段行程无法可靠续接")
    requested_mode, explicit_mode = detect_travel_mode(prefix)
    requested_mode = requested_mode if explicit_mode else travel_mode
    if requested_mode in {"walk", "bike", "drive"} and state["travel_mode"] != requested_mode:
        raise ValueError("首段出行方式与需求不一致")

    def resolve_ref(ref, requested_name, supplied_coord):
        if ref.get("type") == "coord":
            point = ref.get("coordinates") if isinstance(ref.get("coordinates"), dict) else ref
            if not isinstance(supplied_coord, dict):
                raise ValueError("地图选点无法确认")
            try:
                lng, lat = float(point["lng"]), float(point["lat"])
                expected_lng, expected_lat = float(supplied_coord["lng"]), float(supplied_coord["lat"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("地图选点无法确认") from None
            if (not all(math.isfinite(x) for x in (lng, lat, expected_lng, expected_lat))
                    or abs(lng - expected_lng) > 1e-7 or abs(lat - expected_lat) > 1e-7):
                raise ValueError("路线与地图选点不一致")
            return {"type": "coord", "name": ref.get("name") or "地图选点", "lng": lng, "lat": lat}
        if not requested_name:
            raise ValueError("用户指定的地点无法确认")
        requested, ambiguous = agent_tools.find_poi_ambiguous(requested_name)
        if not requested or ambiguous or not requested.get("id"):
            raise ValueError("用户指定的地点无法唯一确认")
        route_id = ref.get("poi_id")
        if not route_id:
            resolved, alternatives = agent_tools.find_poi_ambiguous(ref.get("name") or "")
            if not resolved or alternatives:
                raise ValueError("首段路线地点无法唯一确认")
            route_id = resolved.get("id")
        if route_id != requested["id"]:
            raise ValueError("首段路线与用户指定地点不一致")
        return {"type": "poi", "name": requested["name"], "poi_id": route_id}

    start_name = explicit_start_name(prefix)
    start_name = re.sub(r"(?:步行|走路|骑行|骑车|驾车|开车)$", "", start_name or "").strip()
    end_match = re.search(r"(?:到|前往)\s*([^，,。；;]+)", prefix)
    end_name = re.sub(r"(?:的)?(?:路线|路径|导航).*$", "", end_match.group(1)).strip() if end_match else ""
    resolve_ref(state["start"], start_name, coord_start)
    next_start = resolve_ref(state["end"], end_name, coord_end)
    raw = deepcopy(state["hard_constraints"])
    if raw.get("slope") == "avoid":
        raw.pop("slope")
        raw["avoid_slope"] = True
    allowed = {"avoid_slope", "avoid_steps", "require_verified_accessibility", "max_distance_m",
               "max_duration_s", "excluded_edge_ids"}
    if set(raw) - allowed:
        raise ValueError("首段任务约束无法完整保留")
    constraints = HardConstraints.model_validate(raw).model_dump(mode="python")
    excluded_phrases = re.finditer(
        r"(?:避开|避让|绕开|绕过|别走|不走|不要走|不经过|不要经过|不经|不要从)(.*?)(?=然后|接着|随后|之后|最后|再去|[，,。；;！？!?]|$)",
        full_query,
    )
    for match in excluded_phrases:
        target = match.group(1).strip()
        if target in {"楼梯", "台阶"} and not constraints["avoid_steps"]:
            raise ValueError("首段没有保留避开台阶的要求")
        if target in {"陡坡", "坡路", "坡道"} and not constraints["avoid_slope"]:
            raise ValueError("首段没有保留避坡要求")
        if target and target not in {"楼梯", "台阶", "陡坡", "坡路", "坡道"}:
            raise ValueError("指定避让道路或区域尚无法与路线约束核验")
    if re.search(r"(?:不走|避开|不要走|绕开)(?:楼梯|台阶)|无台阶|不能爬楼梯", full_query) and not constraints["avoid_steps"]:
        raise ValueError("首段没有保留避开台阶的要求")
    if re.search(r"避坡|少爬坡|不想爬坡|(?:避开|绕开|不走)(?:陡坡|坡路|坡道)", full_query) and not constraints["avoid_slope"]:
        raise ValueError("首段没有保留避坡要求")
    if re.search(r"轮椅|无障碍", full_query):
        raise ValueError("候选地点的无障碍接驳条件尚未核实")
    if re.search(r"(?:不超过|不大于|最多|上限|以内).{0,12}\d|\d.{0,12}(?:以内|以下|上限)", full_query):
        raise ValueError("整程距离或时间上限需要重新确认")
    strategy = (state.get("strategy") or {}).get("name")
    if strategy not in {"shortest", "recommended", "scenery", "flat", "greenery"}:
        raise ValueError("首段路线策略无法可靠续接")
    return state, next_start, constraints, strategy


def recheck_route_candidate_stage(
    query: str,
    route: dict,
    coord_start: dict | None,
    coord_end: dict | None,
    travel_mode: str | None,
    uid: str | None,
    execute_tool: Callable,
    *,
    task_revision: int | None = None,
    explicit_start_name: Callable[[str], str | None],
    candidate_constraints: Callable[..., dict],
):
    """Create next-stop candidates only from a verified ordered request."""
    ordered = _ordered_candidate_tail(query)
    if not ordered:
        return None
    prefix, tail = ordered
    state, start, constraints, strategy = verified_continuation_start(
        prefix,
        query,
        route,
        coord_start,
        coord_end,
        travel_mode,
        explicit_start_name=explicit_start_name,
    )
    suffix_modes = re.finditer(r"(?:然后|接着|随后|之后|最后|再)\s*(?:(?:请|帮我|带我|我)\s*)?"
                               r"(步行|走路|骑行|骑车|驾车|开车)\s*(?:去|前往|到|导航到)", query)
    for suffix_mode in suffix_modes:
        requested = {"步行": "walk", "走路": "walk", "骑行": "bike", "骑车": "bike",
                     "驾车": "drive", "开车": "drive"}[suffix_mode.group(1)]
        if requested != state["travel_mode"]:
            raise ValueError("后续路段出行方式不同，需要重新确认完整行程")
    stages = [part.strip(" ，,。；;、") for part in
              re.split(r"(?:然后|接着|随后|之后|最后|再去|再)", tail)
              if part.strip(" ，,。；;、")]
    parsed = []
    for stage in stages:
        if re.search(r"室内|室外|露天|开放中|正在开放|营业中|营业时间|营业的|开门|关门|空调|"
                     r"24\s*小时|二十四小时|全天营业|预约|免费|收费", stage, re.IGNORECASE):
            raise ValueError("后续地点的开放、场地或预约等条件尚无法核实")
        name = re.sub(r"^(?:去|到|前往|导航到)\s*", "", re.split(r"[，,；;]", stage)[0]).strip()
        matches = [poi for poi in agent_tools.load_pois()
                   if name and name in [poi.get("name"), *(poi.get("aliases") or [])]]
        if len(matches) > 1:
            raise ValueError("后续指定地点存在歧义，完整顺序无法确认")
        if matches:
            parsed.append({"query": stage, "destination_poi_id": matches[0]["id"],
                           "activities": [], "subcategories": []})
            continue
        stage_intent = agent_tools.resolve_activity_query(stage)
        if not stage_intent or stage_intent.get("status") != "resolved":
            raise ValueError("后续多站需求无法完整确认")
        parsed.append({"query": stage, "activities": list(stage_intent.get("activities") or []),
                       "subcategories": list(stage_intent.get("subcategories") or [])})
    if not parsed or parsed[0].get("destination_poi_id"):
        raise ValueError("后续指定地点与其他目标的完整顺序无法确认")
    intent = parsed[0]
    activities = list(intent.get("activities") or [])
    categories = list(intent.get("subcategories") or [])
    if not activities and not categories:
        raise ValueError("下一站的地点用途无法确认")
    followups = parsed[1:]
    pending = _place_request_state(tail, activities=activities, subcategories=categories,
        pending_slot="selection", start=start, constraints=constraints, mode=state["travel_mode"],
        follow_up_requests=followups, previous={"root_query": query, "strategy": strategy})
    pending["completed_legs"] = [deepcopy(route)]
    from agents.result_maintenance import capture_dependencies
    pending["result_dependencies"] = capture_dependencies(
        pending["completed_legs"], task_revision=task_revision,
    )
    args = {"start": start, "activities": activities, "subcategories": categories,
            "mode": state["travel_mode"], "constraints": candidate_constraints(
                constraints, pending["completed_legs"], dependencies=pending["result_dependencies"]),
            "max_distance_m": _place_candidate_radius_m(tail, categories),
            "limit": _place_candidate_limit(tail, activities, catalog=False)}
    result, artifact = execute_tool("search_poi_candidates", args, {"query": tail, "uid": uid})
    if isinstance(result, dict):
        from agents.result_maintenance import record_candidate_snapshot
        record_candidate_snapshot(pending, result)
    candidates = artifact.get("candidates") if isinstance(artifact, dict) else None
    if not isinstance(result, dict) or result.get("error") or not isinstance(candidates, list) or not candidates:
        pending["pending_slot"] = "follow_up"
        reason = (result.get("message") if isinstance(result, dict) else None) or "下一站候选暂时无法核验"
        return pending, None, str(reason)[:200]
    master = {poi.get("id"): poi for poi in agent_tools.load_pois() if poi.get("id")}
    verified, seen = [], set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("下一站候选资料无法确认")
        identifier = candidate.get("poi_id")
        poi = master.get(identifier)
        distance = candidate.get("distance_m")
        if distance is None:
            distance = candidate.get("network_distance_m")
        if isinstance(identifier, str) and identifier.startswith("amap:"):
            try:
                lng, lat = float(candidate.get("lng")), float(candidate.get("lat"))
            except (TypeError, ValueError):
                lng = lat = float("nan")
            online_poi = {
                "id": identifier, "name": candidate.get("name"),
                "subcategory": candidate.get("subcategory"),
                "activities": candidate.get("activities") or [],
            }
            identity_ok = (re.fullmatch(r"amap:[A-Za-z0-9_-]{3,80}", identifier)
                           and candidate.get("source") == "amap_online"
                           and isinstance(candidate.get("name"), str) and candidate.get("name")
                           and math.isfinite(lng) and math.isfinite(lat)
                           and -180 <= lng <= 180 and -90 <= lat <= 90
                           and (not activities or agent_tools.matches_activities(online_poi, activities)))
            candidate_name = candidate.get("name")
        else:
            identity_ok = (isinstance(identifier, str) and re.fullmatch(r"poi_\d{3,}", identifier)
                           and bool(poi) and isinstance(poi.get("name"), str)
                           and (not activities or agent_tools.matches_activities(poi, activities)))
            candidate_name = poi.get("name") if poi else None
        if (not identity_ok or identifier in seen
                or isinstance(distance, bool) or not isinstance(distance, (int, float))
                or not math.isfinite(distance) or distance < 0):
            raise ValueError("下一站候选用途或距离无法确认")
        seen.add(identifier)
        verified.append({**candidate, "poi_id": identifier, "place_id": identifier,
                         "name": candidate_name, "distance_m": distance})
    if (result.get("recommendation_order") == "distance_first"
            and any(first["distance_m"] > second["distance_m"]
                    for first, second in zip(verified, verified[1:]))):
        raise ValueError("下一站候选距离顺序无法确认")
    by_category = {}
    for item in verified:
        by_category.setdefault(item.get("subcategory") or "", []).append(item)
    if any(first["distance_m"] > second["distance_m"]
           for group in by_category.values()
           for first, second in zip(group, group[1:])):
        raise ValueError("同类别候选距离顺序无法确认")
    pending["candidate_poi_ids"] = [item["poi_id"] for item in verified]
    pending["candidate_places"] = _candidate_snapshot_rows(verified)
    return pending, verified, None
