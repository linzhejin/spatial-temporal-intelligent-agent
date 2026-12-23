"""Validate metadata used to create a resumable video-upload session."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection


@dataclass(frozen=True)
class ResumableVisionUploadDependencies:
    """Policy, scene and request helpers supplied by the API layer."""

    database_url: str | None
    video_extensions: Collection[str]
    max_video_bytes: int
    chunk_bytes: int
    campus_bounds: dict[str, float]
    error_response: Callable[..., Any]
    flood_assistance_flag: Callable[[Any], tuple[Any, Any]]
    inference_readiness: Callable[[str | None], tuple]
    submission_purpose: Callable[[Any], tuple[Any, Any]]
    trial_mode: Callable[[Any, Any], tuple[Any, Any]]
    secure_filename: Callable[[str], str]
    parse_capture_time: Callable[..., Any]
    parse_capture_provenance: Callable[..., tuple[str, str | None]]
    initialize_database: Callable[[str | None], None]
    scene_exists: Callable[[str | None, str], bool]
    parse_scene_regions: Callable[[Any], Any]
    parse_observation_regions: Callable[[Any], Any]
    validate_trial_regions: Callable[..., Any]
    tag_trial_mode: Callable[[Any, str, str], list[dict]]
    parse_camera_pose: Callable[[Any], Any]


def prepare_resumable_vision_upload(body, *, dependencies: ResumableVisionUploadDependencies):
    """Return normalized upload metadata and an HTTP error response, if invalid."""
    if not isinstance(body, dict):
        return None, dependencies.error_response(
            "invalid_observation_metadata", "视频上传请求内容无效。", 400,
        )

    flood_assistance, error = dependencies.flood_assistance_flag(
        body.get("flood_assistance"),
    )
    if error:
        return None, error
    if flood_assistance:
        return None, dependencies.error_response(
            "flood_assistance_image_only", "积水辅助识别仅支持单张图片，不能续传视频。", 415,
        )

    inference_ready, _, _, _ = dependencies.inference_readiness(dependencies.database_url)
    if not inference_ready:
        return None, dependencies.error_response(
            "vision_not_ready", "视觉模型、依赖或后台工作进程尚未就绪，暂不能提交任务。", 503,
        )

    purpose, error = dependencies.submission_purpose(body.get("purpose"))
    if error:
        return None, error
    trial_mode, error = dependencies.trial_mode(purpose, body.get("trial_mode"))
    if error:
        return None, error

    safe_name = dependencies.secure_filename(str(body.get("filename", "")))
    extension = Path(safe_name).suffix.lower()
    if extension not in dependencies.video_extensions:
        return None, dependencies.error_response(
            "unsupported_media", "分块续传仅支持 MP4、MOV、AVI、WebM 视频。", 415,
        )
    size = body.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        return None, dependencies.error_response("invalid_media_size", "视频文件大小无效。", 400)
    if size > dependencies.max_video_bytes:
        limit = round(dependencies.max_video_bytes / (1024 * 1024))
        return None, dependencies.error_response(
            "media_too_large", f"视频不能超过 {limit} MB。", 413,
        )
    if dependencies.chunk_bytes < 1:
        return None, dependencies.error_response(
            "upload_unavailable", "视频分块大小配置无效。", 503,
        )

    try:
        captured_at = dependencies.parse_capture_time(
            body.get("captured_at"), required=purpose != "trial",
        )
        capture_time_source, capture_timezone = dependencies.parse_capture_provenance(
            body.get("capture_time_source"), body.get("capture_timezone"),
        )
        scene_id = str(body.get("scene_id") or "").strip() or None
        if purpose == "trial" and (
            scene_id or body.get("lng") is not None or body.get("lat") is not None
        ):
            return None, dependencies.error_response(
                "trial_location_not_allowed", "试用影像不关联校园位置或观察场景。", 400,
            )
        if scene_id:
            uuid.UUID(scene_id)
            dependencies.initialize_database(dependencies.database_url)
            if not dependencies.scene_exists(dependencies.database_url, scene_id):
                return None, dependencies.error_response(
                    "vision_scene_not_found", "观察场景不存在，请刷新场景列表。", 404,
                )
            observation_regions = (
                dependencies.parse_scene_regions(body.get("observation_regions"))
                if "observation_regions" in body else None
            )
        else:
            observation_regions = dependencies.parse_observation_regions(
                body.get("observation_regions"),
            )
        region_error = dependencies.validate_trial_regions(
            purpose, observation_regions, "video", trial_mode,
        )
        if region_error:
            return None, region_error
        observation_regions = dependencies.tag_trial_mode(
            observation_regions, purpose, trial_mode,
        )
    except (TypeError, ValueError) as error:
        return None, dependencies.error_response(
            "invalid_observation_metadata", str(error), 400,
        )

    anchor_gcj = None
    raw_lng, raw_lat = body.get("lng"), body.get("lat")
    if raw_lng is not None or raw_lat is not None:
        if raw_lng is None or raw_lat is None:
            return None, dependencies.error_response("invalid_anchor", "经纬度必须同时提供。", 400)
        try:
            lng, lat = float(raw_lng), float(raw_lat)
        except (TypeError, ValueError):
            return None, dependencies.error_response("invalid_anchor", "影像区域坐标无效。", 400)
        bounds = dependencies.campus_bounds
        if not (bounds["west"] - .01 <= lng <= bounds["east"] + .01
                and bounds["south"] - .01 <= lat <= bounds["north"] + .01):
            return None, dependencies.error_response(
                "outside_campus", "观察点需要落在武汉大学校园范围附近。", 400,
            )
        anchor_gcj = {"lng": lng, "lat": lat, "crs": "GCJ02"}

    return {
        "purpose": purpose,
        "trial_mode": trial_mode,
        "safe_name": safe_name,
        "extension": extension,
        "size": size,
        "captured_at": captured_at,
        "capture_time_source": capture_time_source,
        "capture_timezone": capture_timezone,
        "scene_id": scene_id,
        "observation_regions": observation_regions,
        "anchor_gcj": anchor_gcj,
        "camera_stabilized": body.get("camera_stabilized") is True,
        "camera_pose": dependencies.parse_camera_pose(body.get("camera_pose")),
    }, None
