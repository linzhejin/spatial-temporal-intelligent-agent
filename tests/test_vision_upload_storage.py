from __future__ import annotations

from io import BytesIO

import pytest

from api import vision_upload_storage


def _session(tmp_path, monkeypatch, *, upload_id="a" * 32, data=b"ab",
             size=4, offset=2, chunk_size=2, updated_at=100.0):
    monkeypatch.setattr(vision_upload_storage.config, "VISION_UPLOAD_DIR", str(tmp_path))
    session_dir = vision_upload_storage._vision_upload_session_dir(upload_id)
    assert session_dir is not None
    session_dir.mkdir(parents=True)
    (session_dir / "upload.part").write_bytes(data)
    vision_upload_storage._write_vision_upload(session_dir, {
        "upload_id": upload_id,
        "filename": "campus.mp4",
        "extension": ".mp4",
        "size": size,
        "offset": offset,
        "chunk_size": chunk_size,
        "updated_at": updated_at,
    })
    return upload_id, session_dir


def test_create_upload_session_persists_metadata_and_empty_part(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_upload_storage.config, "VISION_UPLOAD_DIR", str(tmp_path))

    response = vision_upload_storage.create_vision_upload_session(
        {"filename": "campus.mp4", "extension": ".mp4", "size": 12,
         "created_by": "manager"},
        upload_dir=tmp_path,
        chunk_size=4,
        now=120.0,
    )

    session_dir = vision_upload_storage._vision_upload_session_dir(response["upload_id"])
    assert response == {
        "upload_id": response["upload_id"], "offset": 0, "size": 12, "chunk_size": 4,
    }
    assert session_dir is not None
    assert (session_dir / "upload.part").read_bytes() == b""
    metadata = vision_upload_storage._read_vision_upload(session_dir)
    assert metadata["created_by"] == "manager"
    assert metadata["created_at"] == metadata["updated_at"] == 120.0


def test_upload_status_truncates_uncommitted_tail_and_returns_committed_offset(
    tmp_path, monkeypatch,
):
    upload_id, session_dir = _session(
        tmp_path, monkeypatch, data=b"abstale", size=6, offset=2,
    )

    result = vision_upload_storage.get_vision_upload_status(
        upload_id, now=120.0, ttl_seconds=3600,
    )

    assert result == {
        "upload_id": upload_id,
        "filename": "campus.mp4",
        "size": 6,
        "offset": 2,
        "chunk_size": 2,
    }
    assert (session_dir / "upload.part").read_bytes() == b"ab"


def test_upload_status_removes_expired_session(tmp_path, monkeypatch):
    upload_id, session_dir = _session(
        tmp_path, monkeypatch, updated_at=100.0,
    )

    with pytest.raises(vision_upload_storage.VisionUploadSessionError) as error:
        vision_upload_storage.get_vision_upload_status(
            upload_id, now=200.0, ttl_seconds=50,
        )

    assert error.value.code == "upload_expired"
    assert not session_dir.exists()


def test_append_upload_chunk_commits_bytes_and_offset_together(tmp_path, monkeypatch):
    upload_id, session_dir = _session(tmp_path, monkeypatch)

    result = vision_upload_storage.append_vision_upload_chunk(
        upload_id,
        requested_offset=2,
        content_length=2,
        stream=BytesIO(b"cd"),
        now=120.0,
    )

    assert result == {"upload_id": upload_id, "offset": 4, "size": 4}
    assert (session_dir / "upload.part").read_bytes() == b"abcd"
    metadata = vision_upload_storage._read_vision_upload(session_dir)
    assert metadata["offset"] == 4
    assert metadata["updated_at"] == 120.0


def test_append_upload_chunk_rejects_stale_offset_without_mutating_session(
    tmp_path, monkeypatch,
):
    upload_id, session_dir = _session(tmp_path, monkeypatch)

    with pytest.raises(vision_upload_storage.VisionUploadSessionError) as error:
        vision_upload_storage.append_vision_upload_chunk(
            upload_id,
            requested_offset=0,
            content_length=2,
            stream=BytesIO(b"cd"),
            now=120.0,
        )

    assert error.value.code == "upload_offset_conflict"
    assert (session_dir / "upload.part").read_bytes() == b"ab"
    assert vision_upload_storage._read_vision_upload(session_dir)["offset"] == 2
