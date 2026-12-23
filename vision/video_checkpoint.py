"""Restore and validate resumable state for segmented video analysis."""

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class VideoResumeState:
    completed_segments: list[dict]
    accident_dense_until_frame: int
    accident_dense_until_seconds: float
    next_detector_sample_time: float
    next_specialized_sample_time: float
    timeline_state: dict
    temporal_context: dict
    frame_index: int
    checkpoint_has_work: bool
    checkpoint_matches: bool
    reset_required: bool


def _empty_temporal_context() -> dict:
    return {
        "frames": [],
        "transforms": [],
        "region_transforms": [],
        "frame_indices": [],
        "frame_times_s": [],
    }


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def restore_video_checkpoint(
    resume_state: dict | None,
    analysis_fingerprint: str,
    *,
    initial_timeline_state: dict,
    has_regions: bool,
    sample_interval_seconds: float,
    temporal_context_seconds: float,
) -> VideoResumeState:
    """Load only state produced by the same analysis contract and valid timeline."""
    saved_checkpoint = resume_state or {}
    checkpoint_has_work = bool(
        saved_checkpoint.get("next_frame_index") or saved_checkpoint.get("segments")
    )
    checkpoint_matches = saved_checkpoint.get("analysis_fingerprint") == analysis_fingerprint
    reset_required = checkpoint_has_work and not checkpoint_matches

    completed_segments = []
    accident_dense_until_frame = -1
    accident_dense_until_seconds = -1.0
    next_detector_sample_time = 0.0
    next_specialized_sample_time = 0.0
    timeline_state = dict(initial_timeline_state)
    temporal_context = _empty_temporal_context()
    if not reset_required:
        completed_segments = list(saved_checkpoint.get("segments", []))
        accident_dense_until_frame = int(
            saved_checkpoint.get("accident_dense_until_frame", -1)
        )
        try:
            accident_dense_until_seconds = float(
                saved_checkpoint.get("accident_dense_until_seconds", -1.0)
            )
            next_detector_sample_time = float(
                saved_checkpoint.get("next_detector_sample_time", 0.0)
            )
            next_specialized_sample_time = float(
                saved_checkpoint.get("next_specialized_sample_time", 0.0)
            )
            saved_timeline = saved_checkpoint.get("timeline_state")
            if isinstance(saved_timeline, dict) and saved_timeline.get("mode") in {
                "undetermined", "nominal_fps", "decoder_pts",
            }:
                timeline_state = {**timeline_state, **saved_timeline}
        except (TypeError, ValueError, OverflowError):
            accident_dense_until_seconds = -1.0
            next_detector_sample_time = 0.0
            next_specialized_sample_time = 0.0
            timeline_state = dict(initial_timeline_state)

        saved_context = saved_checkpoint.get("temporal_context")
        if isinstance(saved_context, dict):
            context_frames = saved_context.get("frames")
            context_transforms = saved_context.get("transforms")
            context_indices = saved_context.get("frame_indices")
            context_times = saved_context.get("frame_times_s")
            context_region_transforms = saved_context.get("region_transforms")
            valid_context = (
                isinstance(context_frames, list)
                and isinstance(context_transforms, list)
                and isinstance(context_indices, list)
                and isinstance(context_times, list)
                and isinstance(context_region_transforms, list)
                and len(context_frames) == len(context_transforms)
                and len(context_frames) == len(context_indices)
                and len(context_frames) == len(context_times)
                and all(_finite_number(value) for value in context_times)
                and all(float(right) > float(left)
                        for left, right in zip(context_times, context_times[1:]))
                and (not has_regions or len(context_frames) == len(context_region_transforms))
                and len(context_indices) <= math.ceil(
                    temporal_context_seconds / sample_interval_seconds,
                ) + 1
            )
            if valid_context:
                temporal_context = {
                    "frames": context_frames,
                    "transforms": context_transforms,
                    "region_transforms": context_region_transforms,
                    "frame_indices": context_indices,
                    "frame_times_s": [float(value) for value in context_times],
                }

    frame_index = (
        int(saved_checkpoint.get("next_frame_index", 0)) if checkpoint_matches else 0
    )
    return VideoResumeState(
        completed_segments=completed_segments,
        accident_dense_until_frame=accident_dense_until_frame,
        accident_dense_until_seconds=accident_dense_until_seconds,
        next_detector_sample_time=next_detector_sample_time,
        next_specialized_sample_time=next_specialized_sample_time,
        timeline_state=timeline_state,
        temporal_context=temporal_context,
        frame_index=frame_index,
        checkpoint_has_work=checkpoint_has_work,
        checkpoint_matches=checkpoint_matches,
        reset_required=reset_required,
    )
