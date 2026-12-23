"""Parse and validate metadata for one administrator vision upload."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection


@dataclass(frozen=True)
class VisionUploadRequestDependencies:
    """Policy and storage lookups needed before accepting an upload stream."""

    database_url: str | None
    image_extensions: Collection[str]
    video_extensions: Collection[str]
    campus_bounds: dict[str, float]
    error_response: Callable[..., Any]
    submission_purpose: Callable[[Any], tuple[Any, Any]]
    trial_mode: Callable[[Any, Any], tuple[Any, Any]]
    flood_assistance_flag: Callable[[Any], tuple[Any, Any]]
    worker_capabilities: Callable[[str | None], dict]
    flood_assistance_ready: Callable[[dict], bool]
    inference_readiness: Callable[[str | None], tuple]
    secure_filename: Callable[[str], str]
    parse_capture_time: Callable[..., Any]
    parse_capture_provenance: Callable[..., tuple[str, str | None]]
    initialize_database: Callable[[str | None], None]
    scene_exists: Callable[[str | None, str], bool]
    parse_scene_regions: Callable[[Any], Any]
    parse_observation_regions: Callable[[Any], Any]
    validate_trial_regions: Callable[..., Any]
    validate_flood_assistance_request: Callable[..., Any]


def validate_vision_upload_request(form, uploaded, *, dependencies: VisionUploadRequestDependencies):
    """Return normalized upload fields and an HTTP error response, if invalid."""
    purpose, error = dependencies.submission_purpose(form.get("purpose"))
    if error:
        return None, error
    trial_mode, error = dependencies.trial_mode(purpose, form.get("trial_mode"))
    if error:
        return None, error
    flood_assistance, error = dependencies.flood_assistance_flag(
        form.get("flood_assistance"),
    )
    if error:
        return None, error

    worker_capabilities = (
        dependencies.worker_capabilities(dependencies.database_url)
        if flood_assistance else {}
    )
    if flood_assistance and not dependencies.flood_assistance_ready(worker_capabilities):
        return None, dependencies.error_response(
            "flood_assistance_not_ready", "积水辅助识别尚未就绪，请稍后重试。", 503,
        )
    if not flood_assistance and purpose != "trial":
        inference_ready, _, _, _ = dependencies.inference_readiness(
            dependencies.database_url,
        )
        if not inference_ready:
            return None, dependencies.error_response(
                "vision_not_ready",
                "视觉模型、依赖或后台工作进程尚未就绪，暂不能提交任务。",
                503,
            )

    if uploaded is None or not uploaded.filename:
        return None, dependencies.error_response(
            "missing_media", "请选择一张图片或一个视频文件。", 400,
        )
    safe_name = dependencies.secure_filename(uploaded.filename)
    extension = Path(safe_name).suffix.lower()
    image_extensions = frozenset(dependencies.image_extensions)
    video_extensions = frozenset(dependencies.video_extensions)
    if extension not in image_extensions | video_extensions:
        return None, dependencies.error_response(
            "unsupported_media",
            "只支持 JPG、PNG、WebP 图片和 MP4、MOV、AVI、WebM 视频。",
            415,
        )
    is_video = extension in video_extensions
    if flood_assistance and is_video:
        return None, dependencies.error_response(
            "flood_assistance_image_only", "积水辅助识别仅支持单张图片。", 415,
        )

    try:
        captured_at = dependencies.parse_capture_time(
            form.get("captured_at"), required=purpose != "trial",
        )
        capture_time_source, capture_timezone = dependencies.parse_capture_provenance(
            form.get("capture_time_source"), form.get("capture_timezone"),
        )
        scene_id = form.get("scene_id", "").strip() or None
        if purpose == "trial" and (scene_id or form.get("lng") or form.get("lat")):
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
                dependencies.parse_scene_regions(form.get("observation_regions"))
                if "observation_regions" in form else None
            )
        else:
            observation_regions = dependencies.parse_observation_regions(
                form.get("observation_regions"),
            )
        region_error = dependencies.validate_trial_regions(
            purpose, observation_regions, "video" if is_video else "image", trial_mode,
        )
        if region_error:
            return None, region_error
        region_error = dependencies.validate_flood_assistance_request(
            flood_assistance, purpose, observation_regions,
            "video" if is_video else "image", worker_capabilities,
        )
        if region_error:
            return None, region_error
    except (TypeError, ValueError) as error:
        return None, dependencies.error_response(
            "invalid_observation_metadata", str(error), 400,
        )

    raw_lng = form.get("lng", "").strip()
    raw_lat = form.get("lat", "").strip()
    anchor_gcj = None
    if raw_lng or raw_lat:
        if not raw_lng or not raw_lat:
            return None, dependencies.error_response(
                "invalid_anchor", "经纬度必须同时提供。", 400,
            )
        try:
            lng, lat = float(raw_lng), float(raw_lat)
        except (TypeError, ValueError):
            return None, dependencies.error_response(
                "invalid_anchor", "影像区域坐标无效。", 400,
            )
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
        "flood_assistance": flood_assistance,
        "worker_capabilities": worker_capabilities,
        "uploaded": uploaded,
        "safe_name": safe_name,
        "extension": extension,
        "image_extensions": image_extensions,
        "video_extensions": video_extensions,
        "is_video": is_video,
        "captured_at": captured_at,
        "capture_time_source": capture_time_source,
        "capture_timezone": capture_timezone,
        "scene_id": scene_id,
        "observation_regions": observation_regions,
        "anchor_gcj": anchor_gcj,
        "camera_stabilized": (
            is_video and form.get("camera_stabilized", "false").strip().lower() == "true"
        ),
        "camera_pose": form.get("camera_pose"),
    }, None
