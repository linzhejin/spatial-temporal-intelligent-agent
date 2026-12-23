"""Monotonic timestamp selection for decoded video frames."""

import math


def decoded_time_seconds(
    capture,
    current_frame_index: int,
    fps: float,
    timeline_state: dict,
    pts_property_id: int | None,
) -> float:
    """Use decoder PTS when reliable, otherwise lock to nominal frame rate."""
    raw_pts = None
    if pts_property_id is not None and hasattr(capture, "get"):
        try:
            value = capture.get(pts_property_id)
        except Exception:
            value = None
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(float(value)) and float(value) >= 0):
            raw_pts = float(value)

    mode = timeline_state["mode"]
    if mode == "undetermined":
        if raw_pts is None:
            timeline_state.update({
                "mode": "nominal_fps", "origin_pts_ms": None,
                "last_pts_ms": None,
            })
            timestamp = current_frame_index / fps
        elif timeline_state["origin_pts_ms"] is None:
            timeline_state["origin_pts_ms"] = raw_pts
            timeline_state["last_pts_ms"] = raw_pts
            timestamp = 0.0
        elif raw_pts > timeline_state["last_pts_ms"]:
            timeline_state["mode"] = "decoder_pts"
            timestamp = (raw_pts - timeline_state["origin_pts_ms"]) / 1000.0
            timeline_state["last_interval_seconds"] = (
                raw_pts - timeline_state["last_pts_ms"]
            ) / 1000.0
            timeline_state["last_pts_ms"] = raw_pts
        else:
            # Some decoders expose PTS but return a constant zero value.
            timeline_state.update({
                "mode": "nominal_fps", "origin_pts_ms": None,
                "last_pts_ms": None,
            })
            timestamp = current_frame_index / fps
    elif mode == "decoder_pts":
        previous_pts = timeline_state.get("last_pts_ms")
        if raw_pts is None or previous_pts is None or raw_pts <= previous_pts:
            raise ValueError("视频呈现时间戳中断或倒退；为避免证据时间错位，已停止分析。")
        timestamp = (raw_pts - timeline_state["origin_pts_ms"]) / 1000.0
        timeline_state["last_interval_seconds"] = (raw_pts - previous_pts) / 1000.0
        timeline_state["last_pts_ms"] = raw_pts
    else:
        timestamp = current_frame_index / fps

    previous_time = timeline_state.get("last_time_seconds")
    if previous_time is not None and timestamp <= previous_time:
        raise ValueError("视频时间轴不是严格递增，无法可靠标注证据时间。")
    if previous_time is not None and timeline_state.get("last_interval_seconds") is None:
        timeline_state["last_interval_seconds"] = timestamp - previous_time
    timeline_state["last_time_seconds"] = timestamp
    return timestamp
