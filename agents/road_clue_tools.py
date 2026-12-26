"""Agent-facing operations for collecting and reviewing road-condition clues."""

import logging
import re
import threading
import time

from spatial.coord_transform import wgs84_to_gcj02

logger = logging.getLogger(__name__)

def normalize_clue_place(value) -> str:
    return re.sub(r"[\s，。；：、,.;:!?！？/\\\-_]+", "", str(value or "").strip()).casefold()[:40]


def _route_fact_presence(row: dict) -> list[str]:
    """Describe structured route fields present in a clue, without validating them."""
    draft = row.get("draft") if isinstance(row.get("draft"), dict) else {}
    facts = ["source_material"] if any(
        row.get(field) for field in ("source_url", "raw_text", "media_ref", "summary")
    ) else []
    if row.get("edge_candidates"):
        facts.append("road_binding")
    if (row.get("status") == "adopted"
            or draft.get("action") in {"closure", "slowdown", "notice"}):
        facts.append("event_state")
    if row.get("valid_from") and row.get("valid_to"):
        facts.append("validity")
    if draft.get("direction") in {"forward", "reverse", "both"}:
        facts.append("direction")
    modes = draft.get("affected_modes") or draft.get("blocked_modes")
    if isinstance(modes, list) and modes:
        facts.append("affected_mode")
    return facts


def query_road_clues(args, ctx):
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
            "route_fact_presence": _route_fact_presence(row),
            "condition_ids": row.get("condition_ids") or [],
            "reported_at": row.get("reported_at"),
            "source_lineage_id": row.get("source_lineage_id"),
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


def run_with_hard_deadline(work, deadline_monotonic, *, on_timeout=None):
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


def collect_road_clues(args, ctx):
    from agents.deadline import current_deadline
    from spatial import road_clues

    tool_started = time.monotonic()
    source = str(args.get("source") or "web").strip()
    if source not in {"web", "official_notice", "whu_public_notice"}:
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
    elif source == "web" and not (query or place or url):
        return {"error": "invalid_tool_request", "message": "请提供道路、地点或网页链接。"}, None
    elif source == "whu_public_notice" and not (query or place or url):
        return {"error": "invalid_tool_request", "message": "请提供道路、地点或网页链接。"}, None
    place_key = normalize_clue_place(
        place or (notice_text[:40] if source == "official_notice" else "") or query or url)
    turn_key = "|".join([
        str((ctx or {}).get("uid") or "anon"),
        source,
        normalize_clue_place(f"{place}|{query}|{url}|{notice_text[:40]}"),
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
    elif source == "web":
        def collect():
            return road_clues.registry["web"].fetch(query=query, url=url, limit=3)
    else:
        def collect():
            from spatial.whu_public_notices import fetch_notice_candidates

            return fetch_notice_candidates(
                query_keyword=query or place or None,
                source_url=url or None,
                deadline_monotonic=collect_deadline,
            )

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
            allowed, retry_after = road_clues.claim_collect(f"{source}:{place_key}")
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
        work_result = run_with_hard_deadline(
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


def report_field_clue(args, ctx, *, ensure_graph):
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
        graph = ensure_graph()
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
