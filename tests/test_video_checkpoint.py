from vision.video_checkpoint import restore_video_checkpoint


def _timeline():
    return {
        "mode": "undetermined",
        "origin_pts_ms": None,
        "last_pts_ms": None,
        "last_time_seconds": None,
        "last_interval_seconds": None,
    }


def test_matching_checkpoint_restores_segments_sampling_and_temporal_context():
    segments = [{"start_seconds": 0.0, "end_seconds": 2.0}]
    context = {
        "frames": [[[]], [[]]],
        "transforms": [None, None],
        "region_transforms": [],
        "frame_indices": [8, 12],
        "frame_times_s": [1.6, 2.4],
    }
    saved_timeline = {
        "mode": "decoder_pts",
        "origin_pts_ms": 1000.0,
        "last_pts_ms": 3400.0,
        "last_time_seconds": 2.4,
        "last_interval_seconds": 0.8,
    }

    state = restore_video_checkpoint({
        "analysis_fingerprint": "same",
        "next_frame_index": 16,
        "segments": segments,
        "accident_dense_until_frame": 20,
        "accident_dense_until_seconds": 4.0,
        "next_detector_sample_time": 3.2,
        "next_specialized_sample_time": 4.0,
        "timeline_state": saved_timeline,
        "temporal_context": context,
    }, "same", initial_timeline_state=_timeline(), has_regions=False,
        sample_interval_seconds=0.8, temporal_context_seconds=15.0)

    assert state.checkpoint_matches is True
    assert state.reset_required is False
    assert state.frame_index == 16
    assert state.completed_segments is segments or state.completed_segments == segments
    assert state.accident_dense_until_frame == 20
    assert state.next_detector_sample_time == 3.2
    assert state.timeline_state == saved_timeline
    assert state.temporal_context["frame_times_s"] == [1.6, 2.4]


def test_changed_fingerprint_discards_saved_segments_and_context():
    state = restore_video_checkpoint({
        "analysis_fingerprint": "old",
        "next_frame_index": 40,
        "segments": [{"end_seconds": 4.0}],
        "timeline_state": {"mode": "decoder_pts", "last_time_seconds": 4.0},
    }, "new", initial_timeline_state=_timeline(), has_regions=False,
        sample_interval_seconds=1.0, temporal_context_seconds=15.0)

    assert state.checkpoint_has_work is True
    assert state.checkpoint_matches is False
    assert state.reset_required is True
    assert state.frame_index == 0
    assert state.completed_segments == []
    assert state.timeline_state == _timeline()
    assert state.temporal_context["frames"] == []


def test_invalid_timing_fields_reset_sampling_state_without_dropping_completed_segments():
    completed = [{"end_seconds": 5.0}]
    state = restore_video_checkpoint({
        "analysis_fingerprint": "same",
        "next_frame_index": 50,
        "segments": completed,
        "accident_dense_until_frame": 60,
        "accident_dense_until_seconds": "bad",
        "next_detector_sample_time": 6.0,
        "next_specialized_sample_time": 7.0,
        "timeline_state": {"mode": "decoder_pts", "last_time_seconds": 5.0},
    }, "same", initial_timeline_state=_timeline(), has_regions=False,
        sample_interval_seconds=1.0, temporal_context_seconds=15.0)

    assert state.frame_index == 50
    assert state.completed_segments == completed
    assert state.accident_dense_until_frame == 60
    assert state.accident_dense_until_seconds == -1.0
    assert state.next_detector_sample_time == 0.0
    assert state.next_specialized_sample_time == 0.0
    assert state.timeline_state == _timeline()


def test_temporal_context_requires_aligned_lengths_monotonic_times_and_region_transforms():
    invalid_context = {
        "frames": [[], []],
        "transforms": [None, None],
        "region_transforms": [None],
        "frame_indices": [4, 8],
        "frame_times_s": [2.0, 1.0],
    }
    state = restore_video_checkpoint({
        "analysis_fingerprint": "same",
        "next_frame_index": 12,
        "temporal_context": invalid_context,
    }, "same", initial_timeline_state=_timeline(), has_regions=True,
        sample_interval_seconds=1.0, temporal_context_seconds=15.0)

    assert state.frame_index == 12
    assert state.temporal_context["frames"] == []


def test_empty_checkpoint_with_new_fingerprint_needs_no_reset_notification():
    state = restore_video_checkpoint({}, "new", initial_timeline_state=_timeline(),
                                     has_regions=False, sample_interval_seconds=1.0,
                                     temporal_context_seconds=15.0)
    assert state.checkpoint_has_work is False
    assert state.reset_required is False
    assert state.frame_index == 0
