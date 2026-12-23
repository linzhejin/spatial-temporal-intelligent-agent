import pytest

from vision.video_timeline import decoded_time_seconds


def _state():
    return {
        "mode": "undetermined",
        "origin_pts_ms": None,
        "last_pts_ms": None,
        "last_time_seconds": None,
        "last_interval_seconds": None,
    }


class Capture:
    def __init__(self, values):
        self.values = iter(values)

    def get(self, _property_id):
        return next(self.values)


def test_decoder_timestamps_become_the_video_time_basis():
    capture = Capture([1200, 1325, 1550])
    state = _state()

    times = [decoded_time_seconds(capture, index, 10.0, state, 8) for index in range(3)]

    assert times == pytest.approx([0.0, 0.125, 0.35])
    assert state["mode"] == "decoder_pts"
    assert state["last_interval_seconds"] == pytest.approx(0.225)


def test_constant_decoder_timestamp_switches_once_to_nominal_fps():
    capture = Capture([0, 0, 250, 500])
    state = _state()

    times = [decoded_time_seconds(capture, index, 10.0, state, 8) for index in range(4)]

    assert times == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert state["mode"] == "nominal_fps"
    assert state["last_time_seconds"] == pytest.approx(0.3)


@pytest.mark.parametrize("interrupted_pts", [None, 1325, -1])
def test_decoder_timestamp_interruption_after_lock_fails_closed(interrupted_pts):
    capture = Capture([1200, 1325, interrupted_pts])
    state = _state()
    decoded_time_seconds(capture, 0, 10.0, state, 8)
    decoded_time_seconds(capture, 1, 10.0, state, 8)

    with pytest.raises(ValueError, match="时间戳中断或倒退"):
        decoded_time_seconds(capture, 2, 10.0, state, 8)


def test_timestamp_state_rejects_non_monotonic_frame_index():
    state = _state()
    capture = Capture([None, None])
    decoded_time_seconds(capture, 2, 10.0, state, 8)

    with pytest.raises(ValueError, match="严格递增"):
        decoded_time_seconds(capture, 2, 10.0, state, 8)
