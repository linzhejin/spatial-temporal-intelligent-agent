"""Prepare a human-review clue draft from one selected vision candidate."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from spatial import notice_ocr, road_clues

logger = logging.getLogger(__name__)

_CANDIDATE_LABELS = {
    "possible_flooding": "疑似积水",
    "possible_construction": "疑似施工物体",
    "possible_accident": "疑似事故或障碍",
    "possible_congestion": "疑似拥堵",
    "possible_crowding": "疑似人群聚集",
    "vehicle_cluster_review": "车辆聚集待复核",
}
_EVENT_TYPES = {
    "possible_flooding": "flooding",
    "possible_accident": "accident",
    "possible_construction": "construction",
}
_EXTRACTABLE_NOTICE_FIELDS = (
    "event_type", "name", "description", "place", "road_hint", "road_segments", "direction",
    "action", "blocked_modes", "affected_modes", "cost_multiplier",
    "valid_from", "valid_to", "evidence",
)
_NONEMPTY_COLLECTION_FIELDS = {"blocked_modes", "affected_modes", "road_segments", "evidence"}


@dataclass(frozen=True)
class VisionClueDraft:
    summary: str
    draft: dict
    onsite_ocr: dict
    onsite_text: str
    field_extraction: dict
    source_tags: list


def build_vision_clue_draft(
    job: dict,
    candidate: dict,
    nearby_edges: list[dict],
    *,
    stale: bool,
    upload_root: Path,
    max_raw_text_chars: int,
) -> VisionClueDraft:
    """Build the clue text and safely add local notice OCR when eligible."""
    candidate_kind = str(candidate.get("kind") or "unknown")
    label = _CANDIDATE_LABELS.get(candidate_kind, "影像候选")
    road_name = str(nearby_edges[0].get("road_name") or "").strip()
    summary = f"{label}：{road_name}" if road_name else f"{label}，待人工核对道路"
    event_type = _EVENT_TYPES.get(candidate_kind, "event")
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    reason = str(candidate.get("reason") or "").strip()
    onsite_ocr = {"status": "not_applicable", "line_count": 0}
    onsite_text = ""
    field_extraction = {"status": "not_applicable", "fields": []}

    if (candidate_kind == "possible_construction" and job.get("media_kind") == "image"
            and job.get("purpose") == "operational" and not stale
            and "research_replay" not in result):
        onsite_ocr = {"status": "unavailable", "line_count": 0}
        field_extraction = {"status": "not_run", "fields": []}
        stored_name = str(job.get("media_path") or "")
        root = Path(upload_root).resolve()
        if stored_name and Path(stored_name).name == stored_name and stored_name not in {".", ".."}:
            image_path = root / stored_name
            try:
                resolved_image = image_path.resolve(strict=True)
                if (resolved_image.parent == root and not image_path.is_symlink()
                        and resolved_image.is_file()):
                    ocr_result = notice_ocr.recognize_notice_file(resolved_image)
                    onsite_text = ocr_result.text.strip()[:max_raw_text_chars]
                    onsite_ocr = {
                        "status": "recognized" if onsite_text else "no_text",
                        "line_count": len(ocr_result.lines),
                    }
            except (OSError, notice_ocr.NoticeOCRUnavailable,
                    notice_ocr.NoticeOCRFailed, notice_ocr.NoticeImageInvalid):
                onsite_ocr = {"status": "unavailable", "line_count": 0}
            except Exception:
                logger.exception("施工现场图片文字识读失败")
                onsite_ocr = {"status": "unavailable", "line_count": 0}

    draft = {
        "event_type": event_type,
        "description": reason[:200],
        "source_excerpt": (onsite_text or reason)[:300],
        "evidence": [reason[:300]] if reason else [],
    }
    if onsite_ocr["status"] == "recognized":
        field_extraction = {"status": "unavailable", "fields": []}
        try:
            extracted = road_clues.extract_notice_draft(onsite_text)
            extracted_draft = extracted.get("draft") if isinstance(extracted, dict) else None
            extracted_draft = extracted_draft if isinstance(extracted_draft, dict) else {}
            confirmed_fields = []
            for field in _EXTRACTABLE_NOTICE_FIELDS:
                value = extracted_draft.get(field)
                has_value = (bool(value) if field in _NONEMPTY_COLLECTION_FIELDS
                             else value is not None and value != "")
                if has_value:
                    draft[field] = value
                    confirmed_fields.append(field)
            field_extraction = {
                "status": "draft_ready" if confirmed_fields else "no_fields",
                "fields": confirmed_fields,
            }
        except Exception:
            logger.info("现场告示字段抽取未完成，保留原始识字文本供人工核对", exc_info=True)

    source_tags = ["vision", "human_review_required"]
    if onsite_ocr["status"] == "recognized":
        source_tags.append("local_onsite_ocr")
        source_tags.append({
            "draft_ready": "onsite_notice_fields_drafted",
            "no_fields": "onsite_notice_fields_not_found",
            "unavailable": "onsite_notice_fields_unavailable",
        }[field_extraction["status"]])
    elif onsite_ocr["status"] == "no_text":
        source_tags.append("local_onsite_ocr_no_text")
    elif onsite_ocr["status"] == "unavailable" and candidate_kind == "possible_construction":
        source_tags.append("onsite_ocr_unavailable")

    return VisionClueDraft(
        summary=summary,
        draft=draft,
        onsite_ocr=onsite_ocr,
        onsite_text=onsite_text,
        field_extraction=field_extraction,
        source_tags=source_tags,
    )
