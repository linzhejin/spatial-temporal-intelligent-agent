from __future__ import annotations

import hashlib
import io
import os
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from api.vision_job_submission import (
    DirectVisionJobSubmissionDependencies,
    FloodAssistanceAnchorRequired,
    VideoUploadSubmissionDependencies,
    submit_completed_video_upload,
    submit_uploaded_vision_job,
)


def _submission(
    tmp_path, payload, *, create_job, resolve_scene=None, move_file=os.replace,
):
    session_dir = tmp_path / "session"
    upload_dir = tmp_path / "media"
    session_dir.mkdir()
    upload_dir.mkdir()
    (session_dir / "upload.part").write_bytes(payload)
    calls = {"job": None, "database_url": None, "scene": None, "pose": None}

    def initialize_database(database_url):
        calls["database_url"] = database_url

    def record_job(database_url, **values):
        calls["database_url"] = database_url
        calls["job"] = values
        return create_job(database_url, **values)

    def record_scene(scene_id, path, media_kind, **overrides):
        calls["scene"] = (scene_id, path, media_kind, overrides)
        return (resolve_scene or (lambda *_args, **_kwargs: {}))(
            scene_id, path, media_kind, **overrides,
        )

    def prepare_pose(value, path, media_kind):
        calls["pose"] = (value, path, media_kind)
        return {"heading": value}

    dependencies = VideoUploadSubmissionDependencies(
        upload_dir=upload_dir,
        database_url="test-database",
        initialize_database=initialize_database,
        create_job=record_job,
        resolve_scene=record_scene,
        prepare_camera_pose=prepare_pose,
        new_job_id=lambda: "job-123",
        move_file=move_file,
        video_header_valid=lambda path, extension: (
            path.read_bytes()[4:8] == b"ftyp" and extension == ".mp4"
        ),
    )
    metadata = {
        "filename": "campus.mp4",
        "extension": ".mp4",
        "size": len(payload),
        "offset": len(payload),
        "created_by": "web",
        "anchor_gcj": {"lng": 114.36, "lat": 30.53, "crs": "GCJ02"},
        "camera_stabilized": True,
        "captured_at": 1_800_000_000.0,
        "capture_time_source": "dji_srt",
        "capture_timezone": "Asia/Shanghai",
        "observation_regions": [{"id": "road", "kind": "road_surface"}],
        "camera_pose": {"heading": 45.0},
        "scene_id": None,
    }
    return session_dir, upload_dir, metadata, dependencies, calls


def test_submission_moves_valid_media_and_creates_job_with_capture_metadata(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom-video"
    session_dir, upload_dir, metadata, dependencies, calls = _submission(
        tmp_path,
        payload,
        create_job=lambda _url, **_values: {"job_id": "job-123", "status": "queued"},
    )

    result = submit_completed_video_upload(
        session_dir, metadata, "operational", dependencies=dependencies,
    )

    stored_path = upload_dir / "job-123.mp4"
    assert result == {"job_id": "job-123", "status": "queued"}
    assert stored_path.read_bytes() == payload
    assert not (session_dir / "upload.part").exists()
    assert calls["database_url"] == "test-database"
    assert calls["job"]["media_path"] == "job-123.mp4"
    assert calls["job"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert calls["job"]["captured_at"] == datetime.fromtimestamp(
        metadata["captured_at"], tz=timezone.utc,
    )
    assert calls["job"]["capture_time_source"] == "dji_srt"
    assert calls["job"]["capture_timezone"] == "Asia/Shanghai"
    assert calls["job"]["purpose"] == "operational"
    assert calls["pose"] == (metadata["camera_pose"], stored_path, "video")


def test_submission_restores_upload_part_if_job_creation_fails(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom-video"
    session_dir, upload_dir, metadata, dependencies, _calls = _submission(
        tmp_path,
        payload,
        create_job=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("database unavailable"),
        ),
    )

    with pytest.raises(RuntimeError, match="database unavailable"):
        submit_completed_video_upload(
            session_dir, metadata, "operational", dependencies=dependencies,
        )

    assert (session_dir / "upload.part").read_bytes() == payload
    assert not (upload_dir / "job-123.mp4").exists()


def test_submission_removes_partial_target_if_file_move_fails(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom-video"

    def partially_move_then_fail(source, target):
        target.write_bytes(source.read_bytes()[:8])
        raise OSError("disk write failed")

    session_dir, upload_dir, metadata, dependencies, _calls = _submission(
        tmp_path,
        payload,
        create_job=lambda *_args, **_kwargs: pytest.fail("job must not be created"),
        move_file=partially_move_then_fail,
    )

    with pytest.raises(OSError, match="disk write failed"):
        submit_completed_video_upload(
            session_dir, metadata, "operational", dependencies=dependencies,
        )

    assert (session_dir / "upload.part").read_bytes() == payload
    assert not (upload_dir / "job-123.mp4").exists()


def test_submission_keeps_media_if_rollback_move_fails(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom-video"

    def move_then_fail_rollback(source, target):
        if source.name == "upload.part":
            os.replace(source, target)
            return
        raise OSError("rollback move failed")

    session_dir, upload_dir, metadata, dependencies, _calls = _submission(
        tmp_path,
        payload,
        create_job=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("database unavailable"),
        ),
        move_file=move_then_fail_rollback,
    )

    with pytest.raises(OSError, match="rollback move failed"):
        submit_completed_video_upload(
            session_dir, metadata, "operational", dependencies=dependencies,
        )

    assert not (session_dir / "upload.part").exists()
    assert (upload_dir / "job-123.mp4").read_bytes() == payload


def test_submission_applies_reviewed_scene_overrides(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom-video"
    scene_id = "00000000-0000-0000-0000-000000000001"
    region = {"id": "scene-road", "kind": "road_surface"}
    session_dir, upload_dir, metadata, dependencies, calls = _submission(
        tmp_path,
        payload,
        create_job=lambda _url, **values: {"job_id": values["media_path"]},
        resolve_scene=lambda *_args, **_kwargs: {
            "anchor_gcj": {"lng": 114.37, "lat": 30.54, "crs": "GCJ02"},
            "camera_stabilized": False,
            "observation_regions": [region],
            "scene_id": scene_id,
        },
    )
    metadata["scene_id"] = scene_id

    submit_completed_video_upload(
        session_dir, metadata, "operational", dependencies=dependencies,
    )

    assert calls["scene"][0] == scene_id
    assert calls["job"]["anchor_gcj"]["lng"] == 114.37
    assert calls["job"]["camera_stabilized"] is False
    assert calls["job"]["observation_regions"] == [region]
    assert calls["job"]["observation_scene_id"] == scene_id
    assert (upload_dir / "job-123.mp4").is_file()


def _direct_submission(tmp_path, *, create_job, initialize_database=None, resolve_scene=None):
    upload_dir = tmp_path / "direct-media"
    calls = {"job": None, "scene": None, "pose": None}

    def store_media(stream, target, extension, *, max_bytes):
        payload = stream.read()
        if len(payload) > max_bytes:
            raise OverflowError("too large")
        target.write_bytes(payload)
        return SimpleNamespace(sha256=hashlib.sha256(payload).hexdigest())

    def record_scene(scene_id, path, media_kind, **overrides):
        calls["scene"] = (scene_id, path, media_kind, overrides)
        return (resolve_scene or (lambda *_args, **_kwargs: {}))(
            scene_id, path, media_kind, **overrides,
        )

    def record_job(database_url, **values):
        calls["job"] = (database_url, values)
        return create_job(database_url, **values)

    def prepare_pose(value, path, media_kind):
        calls["pose"] = (value, path, media_kind)
        return {"heading": value}

    dependencies = DirectVisionJobSubmissionDependencies(
        upload_dir=upload_dir,
        database_url="test-database",
        max_media_bytes=1024,
        image_extensions=frozenset({".png"}),
        video_extensions=frozenset({".mp4"}),
        store_media=store_media,
        initialize_database=initialize_database or (lambda _url: None),
        resolve_scene=record_scene,
        tag_assisted_regions=lambda regions, enabled: list(regions or []) + (
            [{"kind": "assisted"}] if enabled else []
        ),
        tag_trial_mode=lambda regions, purpose, mode: list(regions or []) + (
            [{"kind": f"{purpose}:{mode}"}] if purpose == "trial" else []
        ),
        create_job=record_job,
        admin_identity=lambda: "admin",
        prepare_camera_pose=prepare_pose,
    )
    values = {
        "safe_name": "巡查图.png",
        "extension": ".png",
        "purpose": "operational",
        "trial_mode": "legacy",
        "flood_assistance": False,
        "captured_at": None,
        "capture_time_source": "unknown",
        "capture_timezone": None,
        "scene_id": None,
        "observation_regions": [{"kind": "road_surface"}],
        "anchor_gcj": {"lng": 114.36, "lat": 30.53, "crs": "GCJ02"},
        "camera_stabilized": False,
        "camera_pose": {"heading": 45.0},
        "dependencies": dependencies,
    }
    return io.BytesIO(b"image bytes"), values, dependencies, calls


def test_direct_upload_persists_media_and_creates_job_with_resolved_scene(tmp_path):
    scene_id = "00000000-0000-0000-0000-000000000001"
    region = {"id": "scene-road", "kind": "road_surface"}
    stream, values, _dependencies, calls = _direct_submission(
        tmp_path,
        create_job=lambda _url, **job: {"job_id": job["media_path"]},
        resolve_scene=lambda *_args, **_kwargs: {
            "scene_id": scene_id,
            "anchor_gcj": {"lng": 114.37, "lat": 30.54, "crs": "GCJ02"},
            "camera_stabilized": True,
            "observation_regions": [region],
        },
    )
    values.update(scene_id=scene_id, purpose="trial", trial_mode="traffic")

    job = submit_uploaded_vision_job(stream, **values)

    assert job["job_id"].endswith(".png")
    assert calls["job"][0] == "test-database"
    assert calls["job"][1]["created_by"] == "admin"
    assert calls["job"][1]["anchor_gcj"]["lng"] == 114.37
    assert calls["job"][1]["observation_scene_id"] == scene_id
    assert calls["job"][1]["observation_regions"] == [
        region, {"kind": "trial:traffic"},
    ]
    stored_path = values["dependencies"].upload_dir / job["job_id"]
    assert calls["pose"] == (values["camera_pose"], stored_path, "image")
    assert stored_path.is_file()


def test_direct_upload_removes_stored_media_when_database_is_unavailable(tmp_path):
    stream, values, dependencies, _calls = _direct_submission(
        tmp_path,
        create_job=lambda *_args, **_kwargs: pytest.fail("job must not be created"),
        initialize_database=lambda _url: (_ for _ in ()).throw(RuntimeError("database down")),
    )

    with pytest.raises(RuntimeError, match="database down"):
        submit_uploaded_vision_job(stream, **values)

    assert list(dependencies.upload_dir.iterdir()) == []


def test_assisted_flood_upload_requires_resolved_anchor_and_removes_media(tmp_path):
    stream, values, dependencies, _calls = _direct_submission(
        tmp_path,
        create_job=lambda *_args, **_kwargs: pytest.fail("job must not be created"),
    )
    values["flood_assistance"] = True
    values["anchor_gcj"] = None

    with pytest.raises(FloodAssistanceAnchorRequired):
        submit_uploaded_vision_job(stream, **values)

    assert list(dependencies.upload_dir.iterdir()) == []
