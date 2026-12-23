"""Response-shape adapter between planner results and the existing API contract."""


def _agent_response_to_legacy(resp: dict, coord_start=None, coord_end=None) -> dict:
    """Agent 循环响应 → 前端兼容结构（P4 前端再按 response_kind 细分渲染）。

    response_kind:
      route      → task_type=path_planning，透传路径包（含 via/tour 扩展字段）
      candidates → task_type=candidates，携带候选 POI 列表（P4 渲染卡片）
      clarify    → task_type=unknown，message 为澄清问题，附 clarify.options
      chat       → task_type=chat，reply 为答复
    """
    kind = resp.get("response_kind", "chat")
    route = resp.get("route")

    if kind == "route" and route:
        out = {
            "task_type": "path_planning",
            "response_kind": kind,
            "route_kind": resp.get("route_kind", "direct"),
            "explanation": resp.get("message", ""),
            "start": {"name": route.get("start_name", ""), "type": "coord" if coord_start else "poi"},
            "end": {"name": route.get("end_name", ""), "type": "coord" if coord_end else "poi"},
        }
        # 坐标端点：透传原始 GPS 坐标（前端地图聚焦用）
        if coord_start:
            out["start"]["coordinates"] = {"lng": coord_start.get("lng"), "lat": coord_start.get("lat")}
        if coord_end:
            out["end"]["coordinates"] = {"lng": coord_end.get("lng"), "lat": coord_end.get("lat")}
        for k in ("recommended", "recommended_edge_ids", "shortest", "steps", "pois", "filter_status", "overlap_rate",
                  "recommended_length_m", "shortest_length_m", "length_capped", "degraded",
                  "hard_budget_fallback", "shortest_baseline_feasible",
                  "distance_m", "shortest_distance_m", "applied_weights", "mode",
                  "road_conditions_applied", "road_condition_overview", "road_condition_scope",
                  "route_events", "route_events_status",
                  "duration_min", "shortest_duration_min", "speed_kmh",
                  "legs", "via", "tour", "detour_ratio", "direct_reference_length_m",
                  "direct_reference_verified", "strategy", "route_state",
                  "endpoint_access", "timings_ms", "route_verification"):
            if k in route:
                out[k] = route[k]
        out.setdefault("shortest", out.get("recommended", []))
        out.setdefault("costs", {})
        if resp.get("suggestions"):
            out["suggestions"] = resp["suggestions"]
        else:
            out.setdefault("suggestions", [])
        if isinstance(resp.get("weather"), dict):
            out["weather"] = resp["weather"]
        if isinstance(resp.get("recommendation_candidates"), list):
            out["recommendation_candidates"] = resp["recommendation_candidates"]
        if resp.get("sources"):
            out["sources"] = resp["sources"]
        return out

    if kind == "candidates":
        return {
            "task_type": "candidates",
            "response_kind": kind,
            "message": resp.get("message", ""),
            "candidates": resp.get("candidates") or [],
            "place_request": resp.get("place_request"),
            "sources": resp.get("sources") or [],
        }

    if kind == "no_route":
        return {
            "task_type": "chat", "response_kind": "no_route",
            "message": resp.get("message", ""), "reply": resp.get("message", ""),
            "route_state": resp.get("route_state"),
            "no_path_evidence": resp.get("no_path_evidence"),
        }

    if kind == "clarify":
        clarify = resp.get("clarify") or {}
        out = {
            "task_type": "unknown",
            "response_kind": kind,
            "message": clarify.get("question") or resp.get("message", ""),
            "clarify": clarify,
            "place_request": resp.get("place_request"),
            "sources": resp.get("sources") or [],
        }
        if resp.get("route_verification") is not None:
            out["route_verification"] = resp["route_verification"]
        return out

    if kind == "route_comparison":
        return {
            "task_type": "chat",
            "response_kind": kind,
            "reply": resp.get("message", ""),
            "route_comparison": resp.get("route_comparison"),
            "sources": resp.get("sources") or [],
        }

    out = {
        "task_type": "chat",
        "response_kind": kind,
        "query": "",
        "reply": resp.get("message", ""),
        "sources": resp.get("sources") or [],
    }
    if isinstance(resp.get("weather"), dict):
        out["weather"] = resp["weather"]
    if resp.get("route_verification") is not None:
        out["route_verification"] = resp["route_verification"]
    return out
