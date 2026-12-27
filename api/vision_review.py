"""Privacy-safe evidence serialization for reviewed vision candidates."""

from __future__ import annotations

import math
from datetime import datetime, timezone

_REVIEW_ONLY_CANDIDATE_KINDS = {
    "vehicle_cluster_review", "possible_congestion", "possible_crowding",
    "possible_accident", "possible_flooding", "possible_construction",
}
_EVIDENCE_SUMMARY_FIELDS = (
    "peak_vehicle_count", "peak_person_count", "mean_vehicle_count",
    "max_vehicle_count", "peak_flood_area_ratio", "frames_observed",
)
_NOTICE_FIELDS = {
    "event_type", "name", "description", "place", "road_hint", "road_segments", "direction",
    "action", "blocked_modes", "affected_modes", "cost_multiplier",
    "valid_from", "valid_to", "evidence",
}
_ONSITE_OCR_STATUSES = {"recognized", "no_text", "unavailable", "not_applicable"}
_NOTICE_EXTRACTION_STATUSES = {
    "draft_ready", "no_fields", "unavailable", "not_run", "not_applicable",
}


def valid_review_only_candidate(candidate) -> bool:
    if not isinstance(candidate, dict):
        return False
    return (
        isinstance(candidate.get("kind"), str)
        and candidate["kind"] in _REVIEW_ONLY_CANDIDATE_KINDS
        and candidate.get("review_required") is True
        and candidate.get("auto_publish") is False
    )


def iso_review_time(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)[:64] if value else None


def build_review_evidence(candidate: dict, candidate_index: int,
                          *, onsite_notice_ocr: dict | None = None,
                          field_notice_extraction: dict | None = None) -> dict:
    """Keep a small evidence pointer without exposing local media paths or internals."""
    evidence = candidate.get("evidence") if isinstance(candidate.get("evidence"), dict) else {}
    raw_segments = evidence.get("segments")
    segments = []
    if isinstance(raw_segments, list):
        for segment in raw_segments[:8]:
            if not isinstance(segment, dict):
                continue
            start, end = segment.get("start_seconds"), segment.get("end_seconds")
            if (not _finite_number(start) or not _finite_number(end)
                    or start < 0 or end < start):
                continue
            segments.append({
                "start_seconds": round(float(start), 3),
                "end_seconds": round(float(end), 3),
            })

    raw_summary = evidence.get("summary") if isinstance(evidence.get("summary"), dict) else {}
    numeric_summary = {}
    for key in _EVIDENCE_SUMMARY_FIELDS:
        value = raw_summary.get(key)
        if _finite_number(value):
            numeric_summary[key] = round(float(value), 4) if isinstance(value, float) else value

    result = {
        "candidate_index": candidate_index,
        "candidate_kind": str(candidate.get("kind") or "unknown")[:80],
        "segments": segments,
        "summary": numeric_summary,
    }
    confidence = candidate.get("confidence")
    if _finite_number(confidence) and 0 <= confidence <= 1:
        result["model_score"] = round(float(confidence), 4)
    reason = candidate.get("reason")
    if isinstance(reason, str) and reason.strip():
        result["candidate_note"] = reason.strip()[:300]

    if candidate.get("kind") == "possible_construction":
        for key, limit in (("model_revision", 160), ("model_label", 120)):
            value = raw_summary.get(key)
            if isinstance(value, str) and value.strip():
                result[key] = value.strip()[:limit]
        polygon = raw_summary.get("region_polygon")
        if _valid_region_polygon(polygon):
            result["region_polygon"] = polygon

    raw_association = candidate.get("road_association")
    if isinstance(raw_association, dict):
        association = {
            "status": str(raw_association.get("status") or "unknown")[:32],
            "basis": str(raw_association.get("basis") or "unknown")[:64],
            "calibration_status": str(raw_association.get("calibration_status") or "unknown")[:32],
            "score_semantics": str(raw_association.get("score_semantics") or "")[:96],
        }
        margin = raw_association.get("score_margin")
        if _bounded_score(margin):
            association["score_margin"] = round(float(margin), 4)

        ranked = []
        raw_ranked_edges = raw_association.get("ranked_edges")
        if isinstance(raw_ranked_edges, list):
            for item in raw_ranked_edges[:5]:
                edge = _edge_reference(item)
                if edge is not None:
                    ranked.append(edge)
        association["ranked_edges"] = ranked

        selected = _edge_reference(raw_association.get("selected_edge"))
        if selected is not None:
            association["selected_edge"] = selected
        result["road_association"] = association

    if isinstance(onsite_notice_ocr, dict):
        status = onsite_notice_ocr.get("status")
        line_count = onsite_notice_ocr.get("line_count")
        if (isinstance(status, str) and status in _ONSITE_OCR_STATUSES
                and isinstance(line_count, int) and not isinstance(line_count, bool)
                and 0 <= line_count <= 100):
            result["onsite_notice_ocr"] = {"status": status, "line_count": line_count}

    if isinstance(field_notice_extraction, dict):
        status = field_notice_extraction.get("status")
        fields = field_notice_extraction.get("fields")
        if (isinstance(status, str) and status in _NOTICE_EXTRACTION_STATUSES
                and isinstance(fields, list) and len(fields) <= len(_NOTICE_FIELDS)
                and all(isinstance(field, str) and field in _NOTICE_FIELDS for field in fields)):
            result["field_notice_extraction"] = {"status": status, "fields": fields}
    return result


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _bounded_score(value) -> bool:
    return _finite_number(value) and 0 <= value <= 1


def _valid_region_polygon(value) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            isinstance(point, list)
            and len(point) == 2
            and all(_finite_number(coordinate) and 0 <= coordinate <= 1 for coordinate in point)
            for point in value
        )
    )


def _edge_reference(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    edge = {}
    for key in ("u", "v", "key"):
        value = item.get(key, 0 if key == "key" else None)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        edge[key] = value
    score = item.get("score")
    if not _bounded_score(score):
        return None
    edge["score"] = round(float(score), 4)
    for field in ("ground_contact_overlap_ratio", "region_overlap_ratio"):
        value = item.get(field)
        if _bounded_score(value):
            edge[field] = round(float(value), 4)
    road_name = item.get("road_name")
    if isinstance(road_name, str) and road_name.strip():
        edge["road_name"] = road_name.strip()[:120]
    return edge
