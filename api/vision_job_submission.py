"""Durably move a completed upload into the vision-job media store."""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class VideoUploadSubmissionDependencies:
    upload_dir: Path
    database_url: str | None
    initialize_database: Callable[[str | None], None]
    create_job: Callable[..., Any]
    resolve_scene: Callable[..., dict]
    prepare_camera_pose: Callable[[Any, Path, str], Any]
    new_job_id: Callable[[], Any]
    move_file: Callable[[Path, Path], Any]
    video_header_valid: Callable[[Path, str], bool]


@dataclass(frozen=True)
class DirectVisionJobSubmissionDependencies:
    """I/O and policy hooks for storing one completed image or video upload."""

    upload_dir: Path
    database_url: str | None
    max_media_bytes: int
    image_extensions: frozenset[str]
    video_extensions: frozenset[str]
    store_media: Callable[..., Any]
    initialize_database: Callable[[str | None], None]
    resolve_scene: Callable[..., dict]
    tag_assisted_regions: Callable[[Any, bool], list[dict]]
    tag_trial_mode: Callable[[Any, str, str], list[dict]]
    create_job: Callable[..., Any]
    admin_identity: Callable[[], str | None]
    prepare_camera_pose: Callable[[Any, Path, str], Any]


class FloodAssistanceAnchorRequired(ValueError):
    """The resolved assisted-flood job has no campus location."""


def submit_completed_video_upload(
    session_dir: Path,
    metadata: dict,
    purpose: str,
    *,
    dependencies: VideoUploadSubmissionDependencies,
) -> Any:
    """Move the completed video and create its job, restoring the upload on failure."""
    part_path = session_dir / "upload.part"
    if not dependencies.video_header_valid(part_path, metadata["extension"]):
        raise ValueError("文件内容与扩展名不匹配，或视频文件已损坏。")

    digest = hashlib.sha256()
    with part_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)

    stored_name = f"{dependencies.new_job_id()}{metadata['extension']}"
    target = dependencies.upload_dir / stored_name
    completed_job = None
    try:
        dependencies.move_file(part_path, target)
        try:
            dependencies.initialize_database(dependencies.database_url)
            scene_values = {}
            if metadata.get("scene_id"):
                scene_values = dependencies.resolve_scene(
                    metadata["scene_id"], target, "video",
                    anchor_override=metadata.get("anchor_gcj"),
                    camera_stabilized_override=metadata.get("camera_stabilized"),
                    observation_regions_override=metadata.get("observation_regions"),
                )
            completed_job = dependencies.create_job(
                dependencies.database_url,
                created_by=metadata["created_by"],
                original_name=metadata["filename"],
                media_kind="video",
                media_path=stored_name,
                sha256=digest.hexdigest(),
                anchor_gcj=scene_values.get("anchor_gcj", metadata["anchor_gcj"]),
                camera_stabilized=scene_values.get(
                    "camera_stabilized", metadata["camera_stabilized"],
                ),
                captured_at=(
                    datetime.fromtimestamp(float(metadata["captured_at"]), tz=timezone.utc)
                    if metadata.get("captured_at") is not None else None
                ),
                capture_time_source=metadata.get("capture_time_source", "unknown"),
                capture_timezone=metadata.get("capture_timezone"),
                observation_regions=scene_values.get(
                    "observation_regions", metadata.get("observation_regions") or [],
                ),
                observation_scene_id=scene_values.get("scene_id"),
                camera_pose=dependencies.prepare_camera_pose(
                    metadata.get("camera_pose"), target, "video",
                ),
                purpose=purpose,
            )
        except Exception:
            try:
                dependencies.move_file(target, part_path)
            except Exception:
                # Keep the stored media if it may be the only complete copy.
                target = None
                raise
            target = None
            raise
    finally:
        if completed_job is None and target is not None and part_path.exists():
            target.unlink(missing_ok=True)

    return completed_job


def submit_uploaded_vision_job(
    uploaded_stream,
    *,
    safe_name: str,
    extension: str,
    purpose: str,
    trial_mode: str,
    flood_assistance: bool,
    captured_at: datetime | None,
    capture_time_source: str,
    capture_timezone: str | None,
    scene_id: str | None,
    observation_regions: list[dict] | None,
    anchor_gcj: dict | None,
    camera_stabilized: bool,
    camera_pose: Any,
    dependencies: DirectVisionJobSubmissionDependencies,
) -> Any:
    """Persist uploaded media and its job as one cleanup-aware operation."""
    if extension not in dependencies.image_extensions | dependencies.video_extensions:
        raise ValueError("不支持的影像文件类型。")

    media_kind = "video" if extension in dependencies.video_extensions else "image"
    upload_dir = dependencies.upload_dir.resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{secrets.token_hex(16)}{extension}"
    target = upload_dir / stored_name

    try:
        stored_media = dependencies.store_media(
            uploaded_stream,
            target,
            extension,
            max_bytes=dependencies.max_media_bytes,
        )
        dependencies.initialize_database(dependencies.database_url)
        scene_values = {}
        if scene_id:
            scene_values = dependencies.resolve_scene(
                scene_id,
                target,
                media_kind,
                anchor_override=anchor_gcj,
                camera_stabilized_override=camera_stabilized,
                observation_regions_override=observation_regions,
            )
        final_regions = scene_values.get("observation_regions", observation_regions)
        final_regions = dependencies.tag_assisted_regions(final_regions, flood_assistance)
        final_regions = dependencies.tag_trial_mode(final_regions, purpose, trial_mode)
        final_anchor = scene_values.get("anchor_gcj", anchor_gcj)
        if flood_assistance and final_anchor is None:
            raise FloodAssistanceAnchorRequired(
                "请先在地图上标注这张图片所在的校园区域。",
            )
        return dependencies.create_job(
            dependencies.database_url,
            created_by=dependencies.admin_identity() or "unknown",
            original_name=safe_name[:180],
            media_kind=media_kind,
            media_path=stored_name,
            sha256=stored_media.sha256,
            anchor_gcj=final_anchor,
            camera_stabilized=scene_values.get("camera_stabilized", camera_stabilized),
            captured_at=captured_at,
            capture_time_source=capture_time_source,
            capture_timezone=capture_timezone,
            observation_regions=final_regions,
            observation_scene_id=scene_values.get("scene_id"),
            camera_pose=dependencies.prepare_camera_pose(camera_pose, target, media_kind),
            purpose=purpose,
        )
    except Exception:
        target.unlink(missing_ok=True)
        raise
