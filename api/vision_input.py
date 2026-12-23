"""Validation and normalization for administrator-provided vision inputs."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import config

logger = logging.getLogger(__name__)

_OBSERVATION_REGION_KINDS = {
    "vehicle_lane", "pedestrian", "road_surface", "parking", "exclude",
}


def parse_observation_regions(value) -> list[dict]:
    """Validate normalized polygons supplied by the media annotation UI."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("观察区域数据格式无效。") from error
    if not isinstance(value, list) or len(value) > 24:
        raise ValueError("最多可以标注 24 个观察区域。")

    normalized = []
    seen_ids = set()
    for index, region in enumerate(value):
        kind = region.get("kind") if isinstance(region, dict) else None
        if not isinstance(kind, str) or kind not in _OBSERVATION_REGION_KINDS:
            raise ValueError("观察区域类型无效。")
        polygon = region.get("polygon")
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 128:
            raise ValueError("每个观察区域需要 3 到 128 个顶点。")

        points = []
        for point in polygon:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("观察区域坐标无效。")
            x, y = point
            if (not is_finite_number(x) or not is_finite_number(y)
                    or not 0 <= x <= 1 or not 0 <= y <= 1):
                raise ValueError("观察区域坐标必须是 0 到 1 之间的画面比例。")
            points.append([float(x), float(y)])

        region_id = str(region.get("id") or f"region-{index + 1}")[:64]
        if not region_id or region_id in seen_ids:
            raise ValueError("观察区域标识必须非空且唯一。")
        seen_ids.add(region_id)
        normalized.append({"id": region_id, "kind": kind, "polygon": points})

    if normalized and not any(region["kind"] != "exclude" for region in normalized):
        raise ValueError("排除区域不能单独作为识别范围，请再圈选道路、人行或停车区域。")
    return normalized


def is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def parse_camera_pose(value) -> dict | None:
    """宽容解析无人机相机姿态；非法结构或越界点直接丢弃，不中断上传。"""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if not isinstance(value, dict):
        return None

    trajectory = value.get("trajectory")
    if not isinstance(trajectory, list) or not 1 <= len(trajectory) <= 20000:
        return None
    cleaned_points = []
    for point in trajectory:
        if not isinstance(point, dict):
            continue
        lng, lat = point.get("lng"), point.get("lat")
        if (not is_finite_number(lng) or not is_finite_number(lat)
                or not -180 <= lng <= 180 or not -90 <= lat <= 90):
            continue

        rel_alt_m, abs_alt_m = point.get("rel_alt_m"), point.get("abs_alt_m")
        height_agl_m = point.get("height_agl_m")
        yaw_deg = point.get("yaw_deg")
        gb_yaw_deg, gb_pitch_deg = point.get("gb_yaw_deg"), point.get("gb_pitch_deg")
        gb_roll_deg = point.get("gb_roll_deg")
        focal_len_35mm = point.get("focal_len_35mm")
        seconds = point.get("seconds")
        cleaned_points.append({
            "lng": lng, "lat": lat,
            "rel_alt_m": rel_alt_m if (
                is_finite_number(rel_alt_m) and -500 <= rel_alt_m <= 9000
            ) else None,
            "abs_alt_m": abs_alt_m if (
                is_finite_number(abs_alt_m) and -500 <= abs_alt_m <= 9000
            ) else None,
            "height_agl_m": height_agl_m if (
                is_finite_number(height_agl_m) and -500 <= height_agl_m <= 9000
            ) else None,
            "yaw_deg": yaw_deg if (
                is_finite_number(yaw_deg) and -360 <= yaw_deg <= 360
            ) else None,
            "gb_yaw_deg": gb_yaw_deg if (
                is_finite_number(gb_yaw_deg) and -360 <= gb_yaw_deg <= 360
            ) else None,
            "gb_pitch_deg": gb_pitch_deg if (
                is_finite_number(gb_pitch_deg) and -360 <= gb_pitch_deg <= 360
            ) else None,
            "gb_roll_deg": gb_roll_deg if (
                is_finite_number(gb_roll_deg) and -180 <= gb_roll_deg <= 180
            ) else None,
            "focal_len_35mm": focal_len_35mm if (
                is_finite_number(focal_len_35mm) and 0 < focal_len_35mm <= 2000
            ) else None,
            "seconds": seconds if is_finite_number(seconds) else None,
        })

    if not cleaned_points:
        return None
    result = dict(value)
    result["trajectory"] = cleaned_points
    return result


def load_pose_calibration() -> dict:
    path = (getattr(config, "VISION_POSE_CALIBRATION_PATH", "") or "").strip()
    if not path:
        return {}
    candidate = Path(path)
    if not candidate.is_file():
        return {}
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.info("姿态标定文件无法读取，按未标定处理", exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def prepare_camera_pose(value, media_path, media_kind) -> dict | None:
    """Merge client flight data with image metadata and estimate ground height."""
    from vision import pose_metadata

    client_pose = parse_camera_pose(value)
    image_pose = None
    if media_kind == "image":
        try:
            image_pose = pose_metadata.parse_image_pose(media_path)
        except Exception:
            logger.info("照片 EXIF/XMP 姿态读取失败", exc_info=True)
    merged = pose_metadata.merge_camera_pose(client_pose, image_pose)
    if merged is None:
        return None

    calibration = load_pose_calibration()
    ground_elevation = calibration.get("ground_elevation_m")
    try:
        ground_elevation = float(ground_elevation) if ground_elevation is not None else None
    except (TypeError, ValueError, OverflowError):
        ground_elevation = None
    prepared = pose_metadata.with_height_agl(
        merged,
        ground_offset_m=float(getattr(config, "VISION_GROUND_OFFSET_M", 0.0) or 0.0),
        ground_elevation_m=ground_elevation,
    )
    return parse_camera_pose(prepared)
