"""Single-image decode, detection, and review-evidence assembly."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision.analysis import analyze_observations, build_specialized_candidates
from vision.media_inference import (
    VisionConfigurationError,
    specialized_frame_counts,
    specialized_predictions,
    validate_frame_dimensions,
)


@dataclass(frozen=True)
class ImageAnalysisResult:
    analysis: dict[str, Any]
    width: int
    height: int
    detections: list[dict[str, Any]]
    specialized_observations: list[dict[str, Any]]
    optional_model_errors: dict[str, str]


def analyze_image(path: Path, *, cv2, detector, accident_model, flood_segmenter,
                  regions: list[dict] | None, cancel_check, max_frame_pixels: int | None,
                  require_flood_success: bool, inplace_flood_rgb: bool,
                  automatic_flood: bool) -> ImageAnalysisResult:
    try:
        from PIL import Image
    except ImportError as error:
        raise VisionConfigurationError(
            "缺少图片尺寸校验依赖，请安装 requirements-vision.txt",
        ) from error
    try:
        with Image.open(path) as image:
            validate_frame_dimensions(*image.size, max_pixels=max_frame_pixels)
    except OSError as error:
        raise ValueError("图片无法读取或分辨率无效") from error

    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        # OpenCV can reject valid non-ASCII paths on Windows.
        import numpy as np
        try:
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error):
            frame = None
    if frame is None:
        raise ValueError("图片无法解码，请上传有效的 JPG、PNG 或 WebP 文件")

    height, width = frame.shape[:2]
    validate_frame_dimensions(width, height, max_pixels=max_frame_pixels)
    detections = (
        detector.detect_regions(frame, regions) if regions and hasattr(detector, "detect_regions")
        else detector.detect(frame, tracking=False)
    )
    analysis = analyze_observations(
        [detections], frame_width=width,
        frame_height=height, camera_stabilized=True, regions=regions,
    )
    if inplace_flood_rgb:
        # The flood-only child has already completed detection, so reuse the decoded buffer.
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=frame)
    specialized_observations, failures = specialized_predictions(
        frame, 0.0, regions, accident_model, flood_segmenter, cancel_check,
        flood_frame_is_rgb=inplace_flood_rgb, automatic_flood=automatic_flood,
    )
    analysis["metrics"]["specialized_model_frames"] = specialized_frame_counts(
        specialized_observations,
    )
    optional_model_errors = {
        item["model"]: item["error_type"] for item in failures
    }
    if require_flood_success and "flood" in optional_model_errors:
        raise RuntimeError("积水图片检查未完成；请重试，不能将失败显示为未发现积水。")
    if automatic_flood and "flood" not in optional_model_errors:
        analysis["metrics"]["specialized_model_frames"]["flood"] = 1
    analysis["candidates"].extend(build_specialized_candidates(
        specialized_observations, sample_interval_s=1.0, single_image=True,
        accident_threshold=getattr(accident_model, "threshold", 0.85),
        flood_area_threshold=getattr(flood_segmenter, "min_area_ratio", 0.08),
        flood_single_image_threshold=getattr(
            flood_segmenter, "single_image_trigger_threshold", 0.25,
        ),
    ))
    analysis["flood_review"] = [
        {
            "region_id": item.get("region_id"),
            "flooded_road_area_ratio": item.get("flooded_road_area_ratio"),
            "outline_polygons": item.get("outline_polygons") or [],
            "area_measurement": item.get("area_measurement"),
            "model_id": item.get("model_id"),
            "model_version": item.get("model_version"),
        }
        for item in specialized_observations
        if "flooded_road_area_ratio" in item
        and float(item["flooded_road_area_ratio"]) > 0
        and float(item["flooded_road_area_ratio"])
        < getattr(flood_segmenter, "single_image_trigger_threshold", 0.25)
    ]
    analysis["safety"]["accident_recognition_supported"] = (
        accident_model is not None and "accident" not in optional_model_errors
    )
    analysis["safety"]["flood_segmentation_supported"] = (
        flood_segmenter is not None and "flood" not in optional_model_errors
    )
    return ImageAnalysisResult(
        analysis=analysis,
        width=width,
        height=height,
        detections=detections,
        specialized_observations=specialized_observations,
        optional_model_errors=optional_model_errors,
    )
