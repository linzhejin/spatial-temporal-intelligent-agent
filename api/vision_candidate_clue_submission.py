"""Register one selected vision candidate as a human-review road clue."""

from __future__ import annotations

import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from spatial import road_clues
from spatial.road_clues import ClueSourceUnavailable, ClueStoreUnavailable
from spatial.vision_publication import job_publication_blockers

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VisionCandidateClueDependencies:
    """Adapters and configuration needed to turn one candidate into a clue."""

    ensure_network: Callable[[], tuple[Any, Any]]
    valid_review_only_candidate: Callable[[Any], bool]
    parse_edge_ref: Callable[[dict], Any]
    snap_to_edge: Callable[..., Any]
    vision_suggested_edges_for_job: Callable[..., dict]
    vision_suggestion_error: type[Exception]
    database_url: str | None
    upload_root: Path
    max_event_age_seconds: float
    build_vision_clue_draft: Callable[..., Any]
    candidate_from_snap: Callable[[dict], dict]
    vision_review_evidence: Callable[..., dict]
    create_clues: Callable[..., list]
    clue_public: Callable[..., dict]
    clue_failure: Callable[[Exception], Any]
    error_response: Callable[..., Any]
    success_response: Callable[..., Any]


def submit_vision_candidate_clue(job_id, candidate_index, identity, *, dependencies: VisionCandidateClueDependencies):
    """Build and persist the clue for the selected, reviewed vision candidate."""
    try:
        job_id = str(uuid.UUID(str(job_id)))
        from storage import database, vision_repository
        database.initialize(dependencies.database_url)
        job = vision_repository.get_job(dependencies.database_url, job_id)
    except (ValueError, TypeError, AttributeError):
        return dependencies.error_response("invalid_job_id", "影像任务标识无效。", 400)
    except Exception:
        logger.exception("读取影像线索来源失败")
        return dependencies.error_response("vision_storage_unavailable", "影像任务暂时不可用，请稍后重试。", 503)
    if not job:
        return dependencies.error_response("job_not_found", "影像任务不存在。", 404)
    candidates = (job.get("result") or {}).get("candidates")
    if not isinstance(candidates, list) or not 0 <= candidate_index < len(candidates):
        return dependencies.error_response("vision_candidate_invalid", "影像候选不存在，请重新分析。", 409)
    candidate = candidates[candidate_index]
    if not dependencies.valid_review_only_candidate(candidate):
        return dependencies.error_response("vision_candidate_invalid", "影像候选记录无效。", 409)
    G, err = dependencies.ensure_network()
    if err:
        return err
    # A worker may have projected this particular candidate rather than the
    # whole photo. Re-snap those proposals against the current graph: the
    # worker's distance was from the camera anchor, not an error at the edge.
    association = candidate.get("road_association")
    nearby = []
    if isinstance(association, dict) and association.get("status") in {"matched", "ambiguous"}:
        ranked = association.get("ranked_edges")
        for item in ranked[:5] if isinstance(ranked, list) else []:
            try:
                ref = dependencies.parse_edge_ref({key: item[key] for key in ("u", "v", "key")})
                lng = float(item["snap_lng_gcj"])
                lat = float(item["snap_lat_gcj"])
                if not (math.isfinite(lng) and math.isfinite(lat) and G.has_edge(*ref)):
                    continue
                snap = dependencies.snap_to_edge(G, lng, lat, edge_ref=ref)
                if snap is not None:
                    nearby.append(snap)
            except (KeyError, TypeError, ValueError):
                continue
    if not nearby:
        try:
            # Never let another candidate's outline determine this one's road.
            selected_job = {**job, "result": {**job["result"], "candidates": [candidate]}}
            suggestion = dependencies.vision_suggested_edges_for_job(selected_job, G)
        except dependencies.vision_suggestion_error as error:
            return dependencies.error_response(error.code, error.message, error.status)
        nearby = [item for item in (suggestion.get("suggested_edges") or [])
                  if isinstance(item, dict) and item.get("u") is not None and item.get("v") is not None]
    if not nearby:
        return dependencies.error_response("vision_road_undetermined", "影像位置或道路无法确定，不能登记可采纳的线索。", 409)
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    captured_at = job.get("captured_at")
    captured_ts = captured_at.timestamp() if isinstance(captured_at, datetime) else captured_at
    stale = False
    if not captured_ts:
        stale = True
    else:
        age = time.time() - float(captured_ts)
        stale = age < -300 or age > dependencies.max_event_age_seconds
    clue_draft = dependencies.build_vision_clue_draft(
        job,
        candidate,
        nearby,
        stale=stale,
        upload_root=dependencies.upload_root.resolve(),
        max_raw_text_chars=road_clues.MAX_RAW_TEXT_CHARS,
    )
    summary = clue_draft.summary
    draft = clue_draft.draft
    onsite_ocr = clue_draft.onsite_ocr
    onsite_text = clue_draft.onsite_text
    field_extraction = clue_draft.field_extraction
    source_tags = clue_draft.source_tags
    media_ref = f"/api/manager/vision-jobs/{job_id}/media"
    try:
        clue_rows = road_clues.registry["vision"].fetch(
            summary=summary,
            draft=draft,
            edge_candidates=[dependencies.candidate_from_snap(item) for item in nearby[:5]],
            media_ref=media_ref,
            captured_at=captured_ts,
            job_id=job_id,
            candidate_index=candidate_index,
            raw_text=onsite_text,
            source_tags=source_tags,
            vision_flags={
                "trial": job.get("purpose") == "trial",
                "replay": "research_replay" in result,
                "stale": stale,
                "media_kind": job.get("media_kind"),
                "onsite_notice_ocr": onsite_ocr,
                "field_notice_extraction": field_extraction,
                "evidence_reference": dependencies.vision_review_evidence(
                    candidate, candidate_index, onsite_notice_ocr=onsite_ocr,
                    field_notice_extraction=field_extraction),
            },
        )
        created = dependencies.create_clues(clue_rows, identity)
    except (ClueSourceUnavailable, ClueStoreUnavailable, ValueError) as error:
        return dependencies.clue_failure(error)
    blockers = [blocker.label or blocker.message for blocker in
                job_publication_blockers(job, candidate_index)]
    return dependencies.success_response({
        "clues": [dependencies.clue_public(row, detail=True) for row in created],
        "count": len(created),
        "publishable": not blockers,
        "publish_blockers": blockers,
        "media_url": media_ref,
    }, status=201)
