"""Focused aggregation helpers used when a video-analysis segment is flushed."""
from __future__ import annotations

import math


_TEMPORAL_CANDIDATE_KINDS = frozenset({"possible_congestion", "possible_crowding"})


def merge_temporal_candidates(
    segment_candidates: list[dict],
    context_candidates: list[dict],
    *,
    segment_start_seconds: float,
    segment_end_seconds: float,
    context_start_seconds: float,
) -> list[dict]:
    """Keep one best congestion/crowding candidate per kind and road region."""
    for candidate in segment_candidates:
        if candidate.get("kind") in _TEMPORAL_CANDIDATE_KINDS:
            candidate["_candidate_window_start_seconds"] = round(segment_start_seconds, 3)
            candidate["_candidate_window_end_seconds"] = round(segment_end_seconds, 3)
    for candidate in context_candidates:
        if candidate.get("kind") in _TEMPORAL_CANDIDATE_KINDS:
            candidate["_candidate_window_start_seconds"] = round(context_start_seconds, 3)
            candidate["_candidate_window_end_seconds"] = round(segment_end_seconds, 3)

    selected = {}
    for candidate in segment_candidates + context_candidates:
        kind = candidate.get("kind")
        if kind not in _TEMPORAL_CANDIDATE_KINDS:
            continue
        evidence = candidate.get("evidence", {})
        summary = evidence.get("summary", {}) if isinstance(evidence, dict) else {}
        region_id = summary.get("region_id") if isinstance(summary, dict) else None
        key = (kind, str(region_id) if region_id is not None else None)
        current = selected.get(key)
        current_summary = (
            current.get("evidence", {}).get("summary", {})
            if current and isinstance(current.get("evidence"), dict) else {}
        )
        duration_key = (
            "low_motion_duration_seconds"
            if kind == "possible_congestion" else "region_observed_duration_seconds"
        )
        current_duration = current_summary.get(duration_key, 0)
        candidate_duration = summary.get(duration_key, 0)
        if (current is None or candidate_duration > current_duration
                or (candidate_duration == current_duration
                    and candidate.get("confidence", 0) > current.get("confidence", 0))):
            selected[key] = candidate

    return [
        candidate for candidate in segment_candidates
        if candidate.get("kind") not in _TEMPORAL_CANDIDATE_KINDS
    ] + list(selected.values())


def bounded_preview_frames(
    preview_frames: list[dict],
    preview_frame_times_s: list[float],
    completed_segments: list[dict],
    *,
    preview_interval_seconds: float,
    maximum_preview_frames: int,
) -> list[dict]:
    """Deduplicate preview time buckets and cap the retained evidence frames."""
    last_preview_bucket = max((
        math.floor(float(item["time_seconds"]) / preview_interval_seconds + 1e-9)
        for saved_segment in completed_segments
        for item in saved_segment.get("preview_frames", [])
        if isinstance(item, dict)
        and isinstance(item.get("time_seconds"), (int, float))
        and not isinstance(item.get("time_seconds"), bool)
        and math.isfinite(float(item["time_seconds"]))
    ), default=-1)

    bounded = []
    for item in preview_frames:
        local_index = item.get("frame_index") if isinstance(item, dict) else None
        if (isinstance(local_index, bool) or not isinstance(local_index, int)
                or not 0 <= local_index < len(preview_frame_times_s)):
            continue
        when = preview_frame_times_s[local_index]
        bucket = math.floor(when / preview_interval_seconds + 1e-9)
        if bucket <= last_preview_bucket or bucket >= maximum_preview_frames:
            continue
        detections = item.get("detections")
        if not isinstance(detections, list):
            continue
        bounded.append({
            "time_seconds": round(when, 3),
            "detections": detections[:80],
        })
        last_preview_bucket = bucket
    return bounded


def retain_temporal_context(
    *,
    frames: list,
    transforms: list,
    region_transforms: list,
    frame_indices: list[int],
    frame_times_s: list[float],
    sample_interval_seconds: float,
    context_seconds: float,
    has_regions: bool,
) -> dict:
    """Keep only the trailing frame window needed to bridge adjacent segments."""
    context_limit = max(2, math.ceil(context_seconds / sample_interval_seconds) + 1)
    keep_from = max(0, len(frames) - context_limit)
    return {
        "frames": frames[keep_from:],
        "transforms": (
            [None] + transforms[keep_from + 1:]
            if keep_from < len(frames) else []
        ),
        "region_transforms": (
            region_transforms[keep_from:] if has_regions else []
        ),
        "frame_indices": frame_indices[keep_from:],
        "frame_times_s": frame_times_s[keep_from:],
    }
