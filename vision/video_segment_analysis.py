"""Analyze one video segment and retain the context needed by its successor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vision.analysis import analyze_observations
from vision.video_segments import (
    bounded_preview_frames,
    merge_temporal_candidates,
    retain_temporal_context,
)


@dataclass(frozen=True)
class VideoSegmentInput:
    frames: list[list[dict]]
    transforms: list[list[list[float]] | None]
    region_transforms: list[list[list[float]] | None]
    frame_indices: list[int]
    frame_times_s: list[float]
    temporal_context: dict[str, Any]
    frame_width: int
    frame_height: int
    sample_interval_seconds: float
    camera_stabilized: bool
    regions: list[dict] | None
    tracking_high_threshold: float
    tracking_low_threshold: float
    completed_segments: list[dict]
    preview_interval_seconds: float
    maximum_preview_frames: int
    temporal_context_seconds: float


@dataclass(frozen=True)
class VideoSegmentResult:
    analysis: dict[str, Any]
    temporal_context: dict[str, Any]
    start_seconds: float
    end_seconds: float
    candidate_window_start_seconds: float


def analyze_video_segment(segment: VideoSegmentInput) -> VideoSegmentResult:
    """Build the current segment result, including cross-segment evidence."""
    segment_start = segment.frame_times_s[0]
    segment_end = segment.frame_times_s[-1]
    result = analyze_observations(
        segment.frames,
        frame_width=segment.frame_width,
        frame_height=segment.frame_height,
        sample_interval_s=segment.sample_interval_seconds,
        frame_times_s=segment.frame_times_s,
        camera_stabilized=segment.camera_stabilized,
        frame_transforms=segment.transforms,
        region_transforms=segment.region_transforms if segment.regions else None,
        regions=segment.regions,
        tracking_high_threshold=segment.tracking_high_threshold,
        tracking_low_threshold=segment.tracking_low_threshold,
        include_preview_frames=True,
    )
    context_frames = segment.temporal_context["frames"]
    temporal_frames = context_frames + segment.frames
    temporal_frame_indices = segment.temporal_context["frame_indices"] + segment.frame_indices
    temporal_frame_times_s = segment.temporal_context["frame_times_s"] + segment.frame_times_s
    if context_frames:
        temporal_transforms = segment.temporal_context["transforms"] + [None] + segment.transforms[1:]
        temporal_region_transforms = (
            segment.temporal_context["region_transforms"] + segment.region_transforms
            if segment.regions else None
        )
    else:
        temporal_transforms = segment.transforms
        temporal_region_transforms = segment.region_transforms if segment.regions else None

    if context_frames:
        context_window_start_seconds = temporal_frame_times_s[0]
        temporal_result = analyze_observations(
            temporal_frames,
            frame_width=segment.frame_width,
            frame_height=segment.frame_height,
            sample_interval_s=segment.sample_interval_seconds,
            frame_times_s=temporal_frame_times_s,
            camera_stabilized=segment.camera_stabilized,
            frame_transforms=temporal_transforms,
            region_transforms=temporal_region_transforms,
            regions=segment.regions,
            tracking_high_threshold=segment.tracking_high_threshold,
            tracking_low_threshold=segment.tracking_low_threshold,
            include_preview_frames=True,
        )
        result["candidates"] = merge_temporal_candidates(
            result["candidates"], temporal_result["candidates"],
            segment_start_seconds=segment_start,
            segment_end_seconds=segment_end,
            context_start_seconds=context_window_start_seconds,
        )
        preview_source = temporal_result
        preview_source_times_s = temporal_frame_times_s
    else:
        preview_source = result
        preview_source_times_s = segment.frame_times_s

    result["preview_frames"] = bounded_preview_frames(
        preview_source.get("preview_frames", []),
        preview_source_times_s,
        segment.completed_segments,
        preview_interval_seconds=segment.preview_interval_seconds,
        maximum_preview_frames=segment.maximum_preview_frames,
    )
    candidate_window_start_seconds = (
        temporal_frame_times_s[0] if temporal_frame_times_s else segment_start
    )
    temporal_context = retain_temporal_context(
        frames=temporal_frames,
        transforms=temporal_transforms,
        region_transforms=temporal_region_transforms or [],
        frame_indices=temporal_frame_indices,
        frame_times_s=temporal_frame_times_s,
        sample_interval_seconds=segment.sample_interval_seconds,
        context_seconds=segment.temporal_context_seconds,
        has_regions=bool(segment.regions),
    )
    return VideoSegmentResult(
        analysis=result,
        temporal_context=temporal_context,
        start_seconds=segment_start,
        end_seconds=segment_end,
        candidate_window_start_seconds=candidate_window_start_seconds,
    )
