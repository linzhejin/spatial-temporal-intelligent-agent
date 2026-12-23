from vision.video_segments import (
    bounded_preview_frames,
    merge_temporal_candidates,
    retain_temporal_context,
)


def _candidate(kind, *, region="road", duration=0, confidence=0.5):
    duration_key = (
        "low_motion_duration_seconds"
        if kind == "possible_congestion" else "region_observed_duration_seconds"
    )
    return {
        "kind": kind,
        "confidence": confidence,
        "evidence": {"summary": {"region_id": region, duration_key: duration}},
    }


def test_temporal_candidate_merge_prefers_longer_event_then_confidence():
    ordinary = {"kind": "possible_obstruction", "confidence": 0.7}
    shorter = _candidate("possible_congestion", duration=5, confidence=0.99)
    longer = _candidate("possible_congestion", duration=8, confidence=0.4)
    tied = _candidate("possible_crowding", duration=7, confidence=0.8)
    stronger_tie = _candidate("possible_crowding", duration=7, confidence=0.9)

    merged = merge_temporal_candidates(
        [ordinary, shorter, tied], [longer, stronger_tie],
        segment_start_seconds=10.0,
        segment_end_seconds=15.0,
        context_start_seconds=7.0,
    )

    assert merged == [ordinary, longer, stronger_tie]
    assert shorter["_candidate_window_start_seconds"] == 10.0
    assert longer["_candidate_window_start_seconds"] == 7.0
    assert longer["_candidate_window_end_seconds"] == 15.0


def test_preview_frames_skip_old_buckets_invalid_indexes_and_global_cap():
    saved = [{"preview_frames": [{"time_seconds": 0.0}]}]
    previews = [
        {"frame_index": 0, "detections": []},
        {"frame_index": 1, "detections": list(range(90))},
        {"frame_index": 2, "detections": ["kept"]},
        {"frame_index": True, "detections": []},
        {"frame_index": 5, "detections": []},
    ]

    result = bounded_preview_frames(
        previews,
        [0.0, 1.0, 2.0, 3.0, 4.0],
        saved,
        preview_interval_seconds=1.0,
        maximum_preview_frames=2,
    )

    assert result == [
        {"time_seconds": 1.0, "detections": list(range(80))},
    ]


def test_temporal_context_keeps_trailing_aligned_frames_and_region_transforms():
    frames = list("abcde")
    transforms = [None, "t1", "t2", "t3", "t4"]
    regions = ["r0", "r1", "r2", "r3", "r4"]

    context = retain_temporal_context(
        frames=frames,
        transforms=transforms,
        region_transforms=regions,
        frame_indices=[10, 11, 12, 13, 14],
        frame_times_s=[1.0, 2.0, 3.0, 4.0, 5.0],
        sample_interval_seconds=1.0,
        context_seconds=2.0,
        has_regions=True,
    )

    assert context == {
        "frames": list("cde"),
        "transforms": [None, "t3", "t4"],
        "region_transforms": ["r2", "r3", "r4"],
        "frame_indices": [12, 13, 14],
        "frame_times_s": [3.0, 4.0, 5.0],
    }
