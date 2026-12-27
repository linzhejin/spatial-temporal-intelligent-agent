"""Source-specific intake for administrator-submitted road clues."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

from agents import web_evidence
from spatial import notice_ocr, road_clues
from spatial.coord_transform import wgs84_to_gcj02
from spatial.road_clues import (
    ClueExtractionError, ClueNotPublishable, ClueSourceUnavailable,
    ClueStoreUnavailable,
)
from spatial.whu_public_notices import fetch_notice_candidates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ManagerClueSubmissionDependencies:
    """HTTP adapters and storage hooks used by clue-source intake."""

    ensure_network: Callable[[], tuple[Any, Any]]
    notice_edge_candidates: Callable[..., list]
    create_clues: Callable[..., list]
    clue_public: Callable[..., dict]
    notice_image_ref: Callable[[dict], Any]
    store_notice_image: Callable[..., str]
    clue_failure: Callable[[Exception], Any]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]


def submit_manager_clue(body: dict, identity: str, *, dependencies: ManagerClueSubmissionDependencies):
    """Create road-clue candidates from one validated administrator request."""
    kind = body.get("kind")
    try:
        if kind == "management_registry":
            try:
                candidates = road_clues.registry["management_registry"].fetch(**body)
            except ValueError as error:
                return dependencies.error_response("invalid_clue_source", str(error), 400)
            G, err = dependencies.ensure_network()
            if err:
                return err
            for candidate in candidates:
                candidate["edge_candidates"] = dependencies.notice_edge_candidates(G, candidate["draft"])
            created = dependencies.create_clues(candidates, identity)
            return dependencies.success_response({"clues": [dependencies.clue_public(row, detail=True) for row in created],
                        "count": len(created)}, status=201)
        if kind == "official_notice":
            raw_text = str(body.get("raw_text") or "").strip()
            manual = bool(body.get("manual"))
            image_ref = dependencies.notice_image_ref(body)
            media_ref = body.get("media_ref") or body.get("media_id") or image_ref
            local_ocr = False
            if image_ref and image_ref.startswith("data:image/"):
                image_bytes, image_mime, pixels = notice_ocr.decode_notice_image(image_ref)
                if not raw_text and not manual:
                    ocr_result = notice_ocr.recognize_notice_pixels(pixels)
                    raw_text = ocr_result.text.strip()
                    if not raw_text:
                        return dependencies.error_response(
                            "notice_ocr_empty",
                            "没有从截图中读出文字。请换一张清晰图片，或手动粘贴通知内容。",
                            422,
                        )
                    local_ocr = True
                media_ref = dependencies.store_notice_image(image_bytes, image_mime)
            if not raw_text and not (manual and media_ref) and not image_ref:
                if media_ref:
                    return dependencies.error_response("image_extraction_unavailable",
                                "截图引用不是可读取的图片链接；请粘贴通知原文或使用人工补录。", 400)
                return dependencies.error_response("missing_raw_text", "请粘贴官方通知原文", 400)
            source_url = body.get("source_url")
            if source_url:
                source_url = web_evidence._public_url(str(source_url))
                if not source_url:
                    return dependencies.error_response("invalid_source_url", "来源链接必须是公开的 http/https 地址", 400)
            if manual:
                draft = body.get("draft") if isinstance(body.get("draft"), dict) else {}
                candidates = road_clues.registry["official_notice"].fetch(
                    text=raw_text,
                    summary=body.get("summary") or (
                        raw_text[:road_clues.MAX_SUMMARY_CHARS] if raw_text else
                        "官方通知截图待人工核对" if media_ref else None),
                    draft=draft,
                    confidence=0.0,
                    source_url=source_url,
                    media_ref=media_ref,
                    reported_at=body.get("reported_at"),
                    manual=True,
                )
                for candidate in candidates:
                    candidate["status"] = "reviewing"
                    candidate["need_human"] = True
            elif raw_text:
                source_tags = (
                    ["official_notice", "local_ocr", "human_review_required"]
                    if local_ocr else None
                )
                try:
                    candidates = road_clues.registry["official_notice"].fetch(
                        text=raw_text,
                        source_url=source_url,
                        media_ref=media_ref,
                        source_tags=source_tags,
                        reported_at=body.get("reported_at"),
                    )
                except road_clues.ClueExtractionError:
                    if not local_ocr:
                        raise
                    candidates = road_clues.registry["official_notice"].fetch(
                        text=raw_text,
                        summary="截图识别待核对：" + raw_text[:35],
                        draft={},
                        confidence=0.0,
                        source_url=source_url,
                        media_ref=media_ref,
                        source_tags=source_tags,
                        reported_at=body.get("reported_at"),
                        manual=True,
                    )
                if local_ocr:
                    for candidate in candidates:
                        candidate["status"] = "reviewing"
                        candidate["need_human"] = True
            else:
                candidates = road_clues.registry["official_notice"].fetch(
                    text="",
                    media_ref=image_ref,
                    source_url=source_url,
                    reported_at=body.get("reported_at"),
                )
            G, err = dependencies.ensure_network()
            if err:
                return err
            for candidate in candidates:
                candidate["edge_candidates"] = dependencies.notice_edge_candidates(G, candidate["draft"])
            created = dependencies.create_clues(candidates, identity)
            return dependencies.success_response({"clues": [dependencies.clue_public(row, detail=True) for row in created],
                        "count": len(created)}, status=201)
        if kind == "web":
            query = str(body.get("query") or "").strip()
            url = str(body.get("url") or "").strip()
            if not query and not url:
                return dependencies.error_response("missing_query", "请提供检索词或网页链接", 400)
            candidates = road_clues.registry["web"].fetch(query=query, url=url, limit=3)
            created = dependencies.create_clues(candidates, identity)
            return dependencies.success_response({"clues": [dependencies.clue_public(row, detail=True) for row in created],
                        "count": len(created),
                        "message": "" if created else "没有找到网页结果。"}, status=201)
        if kind == "whu_public_notice":
            candidates = fetch_notice_candidates(
                query_keyword=str(body.get("query") or "").strip() or None,
                source_url=str(body.get("url") or "").strip() or None,
            )

            def _unregistered(rows):
                with road_clues.clue_store_lock():
                    known_urls = {
                        road_clues._canonical_source_url(row.get("source_url"))
                        for row in road_clues.list_clues(kind="official_notice")
                        if row.get("source_url")
                    }
                    return [
                        row for row in rows
                        if road_clues._canonical_source_url(row.get("source_url"))
                        not in known_urls
                    ]

            candidates = _unregistered(candidates)
            if not candidates:
                return dependencies.success_response({
                    "clues": [], "count": 0,
                    "message": "没有发现新的道路相关通知；已登记过的链接不会重复加入。",
                })
            graph, network_error = dependencies.ensure_network()
            if network_error:
                return network_error
            for candidate in candidates:
                candidate["edge_candidates"] = dependencies.notice_edge_candidates(
                    graph, candidate.get("draft") or {},
                )

            with road_clues.clue_store_lock():
                known_urls = {
                    road_clues._canonical_source_url(row.get("source_url"))
                    for row in road_clues.list_clues(kind="official_notice")
                    if row.get("source_url")
                }
                candidates = [
                    candidate for candidate in candidates
                    if road_clues._canonical_source_url(candidate.get("source_url"))
                    not in known_urls
                ]
                if not candidates:
                    return dependencies.success_response({
                        "clues": [], "count": 0,
                        "message": "没有发现新的道路相关通知；已登记过的链接不会重复加入。",
                    })
                created = dependencies.create_clues(candidates, identity)
            all_expired = bool(created) and all(
                row.get("status") == "expired" for row in created
            )
            return dependencies.success_response({
                "clues": [dependencies.clue_public(row, detail=True) for row in created],
                "count": len(created),
                "message": (
                    "读取到的公开通知有效期已结束，已留档为过期线索，不参与当前路线判断。"
                    if all_expired else
                    "公开通知只作为待复核线索，需人工确认道路和有效时间。"
                ),
            }, status=201)
        coord = body.get("coord")
        crs = str(body.get("crs") or (coord or {}).get("crs") or "").strip().upper().replace("-", "")
        if crs and crs not in {"GCJ02", "WGS84"}:
            return dependencies.error_response("invalid_crs", "坐标系只能明确写 GCJ02 或 WGS84", 400)
        if coord is not None:
            if not isinstance(coord, dict):
                return dependencies.error_response("invalid_coord", "坐标格式无效", 400)
            if not crs:
                return dependencies.error_response("coord_crs_required", "请明确坐标是 GCJ02 还是 WGS84，不能猜测", 400)
            try:
                lng, lat = float(coord.get("lng")), float(coord.get("lat"))
            except (TypeError, ValueError):
                return dependencies.error_response("invalid_coord", "坐标格式无效", 400)
            if not (math.isfinite(lng) and math.isfinite(lat)):
                return dependencies.error_response("invalid_coord", "坐标格式无效", 400)
            if crs == "WGS84":
                lng, lat = wgs84_to_gcj02(lng, lat)
            coord = {"lng": lng, "lat": lat}
        G, err = dependencies.ensure_network()
        if err:
            return err
        candidates = road_clues.registry["ugc_report"].fetch(
            place=body.get("place"),
            coord=coord,
            description=body.get("description"),
            media_ref=body.get("media_id") or body.get("media_ref"),
            graph=G,
            input_crs=crs or None,
        )
        for candidate in candidates:
            text_candidates = dependencies.notice_edge_candidates(
                G, candidate.get("draft") or {},
            )
            if not text_candidates:
                continue
            merged, seen = [], set()
            for edge in (candidate.get("edge_candidates") or []) + text_candidates:
                edge_identity = (edge.get("u"), edge.get("v"), edge.get("key", 0))
                if edge_identity in seen:
                    continue
                seen.add(edge_identity)
                merged.append(edge)
                if len(merged) >= road_clues.MAX_EDGE_CANDIDATES:
                    break
            candidate["edge_candidates"] = merged
        created = dependencies.create_clues(candidates, identity)
        return dependencies.success_response({"clues": [dependencies.clue_public(row, detail=True) for row in created],
                    "count": len(created)}, status=201)
    except (ClueExtractionError, ClueSourceUnavailable, ClueNotPublishable,
            ClueStoreUnavailable, notice_ocr.NoticeOCRUnavailable,
            notice_ocr.NoticeOCRFailed, ValueError) as error:
        return dependencies.clue_failure(error)
    except Exception:
        logger.exception("登记路况线索失败")
        return dependencies.error_response("clue_create_failed", "线索登记失败，请稍后重试", 500)
