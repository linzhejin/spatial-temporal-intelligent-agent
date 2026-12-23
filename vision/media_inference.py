"""Shared frame validation and optional-model inference for media analysis."""
from __future__ import annotations

import logging
import math

import config


logger = logging.getLogger(__name__)


class VisionConfigurationError(RuntimeError):
    """The optional vision runtime or its model is not usable."""


class VisionAnalysisCancelled(RuntimeError):
    """A media analysis was cancelled between sampled frames."""


def validate_frame_dimensions(width: int, height: int, *, max_pixels: int | None = None) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("影像分辨率无效")
    limit = config.VISION_MAX_FRAME_PIXELS if max_pixels is None else min(
        config.VISION_MAX_FRAME_PIXELS, max_pixels,
    )
    if width * height > limit:
        prefix = "试用影像" if max_pixels is not None else "影像"
        raise ValueError(f"{prefix}分辨率超过 {limit:,} 像素上限，请先裁剪或降低分辨率。")


def _region_crop(frame, region: dict):
    height, width = frame.shape[:2]
    points = region.get("polygon") or []
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    x1 = max(0, min(width - 1, int(min(xs) * width)))
    y1 = max(0, min(height - 1, int(min(ys) * height)))
    x2 = max(x1 + 1, min(width, int(max(xs) * width + 0.999)))
    y2 = max(y1 + 1, min(height, int(max(ys) * height + 0.999)))
    return frame[y1:y2, x1:x2]


def specialized_predictions(frame, time_seconds, regions, accident_model, flood_segmenter,
                            cancel_check=None, *, flood_frame_is_rgb=False, automatic_flood=False):
    if accident_model is None and flood_segmenter is None:
        return [], []
    observations = []
    failures = []
    road_regions = [region for region in regions or []
                    if isinstance(region, dict) and region.get("kind") in {"vehicle_lane", "road_surface"}]
    if accident_model is not None and road_regions:
        vehicle_lanes = [item for item in road_regions if item.get("kind") == "vehicle_lane"]
        accident_regions = vehicle_lanes or road_regions[:1]
        for region in accident_regions:
            try:
                prediction = accident_model.predict(_region_crop(frame, region))
                observations.append({
                    "time_seconds": float(time_seconds),
                    "traffic_accident_probability": prediction["traffic_accident_probability"],
                    "accident_model_id": prediction["model_id"],
                    "region_id": str(region.get("id") or "road"),
                })
            except Exception as error:
                logger.exception("Optional accident model inference failed for ROI %s", region.get("id"))
                failures.append({"model": "accident", "error_type": type(error).__name__})
    if flood_segmenter is not None:
        flood_regions = [region for region in regions or []
                         if isinstance(region, dict) and region.get("kind") == "road_surface"]
        try:
            if automatic_flood:
                import cv2
                frame_rgb = frame if flood_frame_is_rgb else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                predictions = flood_segmenter.predict_automatic(frame_rgb, cancel_check=cancel_check)
                observations.extend(
                    {"time_seconds": float(time_seconds), **prediction}
                    for prediction in predictions.values()
                )
            elif hasattr(flood_segmenter, "predict_regions"):
                import cv2
                frame_rgb = frame if flood_frame_is_rgb else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                predictions = flood_segmenter.predict_regions(
                    frame_rgb, flood_regions, cancel_check=cancel_check,
                )
                observations.extend(
                    {"time_seconds": float(time_seconds), **prediction}
                    for prediction in predictions.values()
                )
            else:
                for region in flood_regions:
                    prediction = flood_segmenter.predict(frame, region)
                    if prediction is not None:
                        observations.append({"time_seconds": float(time_seconds), **prediction})
        except Exception as error:
            if cancel_check and cancel_check():
                raise VisionAnalysisCancelled("管理员已取消该影像任务") from error
            logger.exception("Optional flood segmentation inference failed")
            failures.append({"model": "flood", "error_type": type(error).__name__})
    return observations, failures


def specialized_frame_counts(observations: list[dict]) -> dict[str, int]:
    frames = {"accident": set(), "flood": set()}
    for item in observations:
        when = item.get("time_seconds") if isinstance(item, dict) else None
        if isinstance(when, bool) or not isinstance(when, (int, float)) or not math.isfinite(when):
            continue
        if "traffic_accident_probability" in item:
            frames["accident"].add(round(float(when), 3))
        if "flooded_road_area_ratio" in item:
            frames["flood"].add(round(float(when), 3))
    return {kind: len(values) for kind, values in frames.items()}
