"""File and lock operations for resumable vision uploads."""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import BinaryIO

import config


logger = logging.getLogger(__name__)
_VISION_UPLOAD_TTL_SECONDS = 24 * 60 * 60


class VisionUploadSessionError(Exception):
    """A resumable-upload state conflict with an API-safe error description."""

    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code = code
        self.status = status


def _vision_upload_root() -> Path:
    return Path(config.VISION_UPLOAD_DIR).resolve() / ".resumable"


def _vision_upload_session_dir(upload_id: str) -> Path | None:
    if not re.fullmatch(r"[a-f0-9]{32}", upload_id or ""):
        return None
    root = _vision_upload_root()
    candidate = root / upload_id
    return candidate if candidate.parent == root else None


@contextmanager
def _lock_vision_upload(session_dir: Path):
    """Serialize status, chunk and completion operations across app workers."""
    lock_path = session_dir / ".lock"
    handle = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _read_vision_upload(session_dir: Path) -> dict | None:
    try:
        with (session_dir / "metadata.json").open("r", encoding="utf-8") as source:
            metadata = json.load(source)
    except (OSError, json.JSONDecodeError):
        return None
    return metadata if isinstance(metadata, dict) else None


def _write_vision_upload(session_dir: Path, metadata: dict) -> None:
    temporary = session_dir / "metadata.json.tmp"
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(metadata, output, ensure_ascii=False)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, session_dir / "metadata.json")


def create_vision_upload_session(
    metadata: dict,
    *,
    upload_dir: Path,
    chunk_size: int,
    now: float | None = None,
) -> dict:
    """Create the session directory and initial resumable-upload metadata."""
    if chunk_size < 1:
        raise ValueError("视频分块大小配置无效。")
    sessions_root = Path(upload_dir).resolve() / ".resumable"
    sessions_root.mkdir(parents=True, exist_ok=True)
    _cleanup_expired_vision_uploads(sessions_root)

    upload_id = secrets.token_hex(16)
    session_dir = sessions_root / upload_id
    session_dir.mkdir(mode=0o700)
    (session_dir / "upload.part").touch()
    current_time = time.time() if now is None else now
    session_metadata = {
        **metadata,
        "upload_id": upload_id,
        "offset": 0,
        "chunk_size": chunk_size,
        "created_at": current_time,
        "updated_at": current_time,
    }
    _write_vision_upload(session_dir, session_metadata)
    return {
        "upload_id": upload_id,
        "offset": 0,
        "size": session_metadata["size"],
        "chunk_size": chunk_size,
    }


def get_vision_upload_status(
    upload_id: str,
    *,
    now: float | None = None,
    ttl_seconds: float = _VISION_UPLOAD_TTL_SECONDS,
) -> dict:
    """Return committed upload progress and repair any uncommitted file tail."""
    session_dir = _vision_upload_session_dir(upload_id)
    if session_dir is None or not session_dir.is_dir():
        raise VisionUploadSessionError(
            "upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404,
        )

    expired = False
    with _lock_vision_upload(session_dir):
        metadata = _read_vision_upload(session_dir)
        if not metadata:
            raise VisionUploadSessionError(
                "upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404,
            )
        current_time = time.time() if now is None else now
        if current_time - float(metadata.get("updated_at", 0)) > ttl_seconds:
            expired = True
        elif metadata.get("completed_job"):
            return {
                "upload_id": upload_id,
                "size": metadata["size"],
                "offset": metadata["size"],
                "completed": True,
                "job": metadata["completed_job"],
            }
        else:
            part_path = session_dir / "upload.part"
            offset = int(metadata.get("offset", 0))
            if not part_path.is_file() or part_path.stat().st_size < offset:
                raise VisionUploadSessionError(
                    "upload_data_unavailable",
                    "已上传的视频数据不完整，请重新选择视频。",
                    409,
                )
            if part_path.stat().st_size > offset:
                with part_path.open("r+b") as output:
                    output.truncate(offset)
            return {
                "upload_id": upload_id,
                "filename": metadata["filename"],
                "size": metadata["size"],
                "offset": offset,
                "chunk_size": metadata["chunk_size"],
            }

    if expired:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise VisionUploadSessionError(
            "upload_expired", "视频续传任务已过期，请重新选择视频。", 410,
        )
    raise AssertionError("upload status did not return a result")


def append_vision_upload_chunk(
    upload_id: str,
    *,
    requested_offset: int,
    content_length: int | None,
    stream: BinaryIO,
    now: float | None = None,
) -> dict:
    """Append one correctly sized chunk and atomically advance committed metadata."""
    session_dir = _vision_upload_session_dir(upload_id)
    if session_dir is None or not session_dir.is_dir():
        raise VisionUploadSessionError(
            "upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404,
        )

    with _lock_vision_upload(session_dir):
        metadata = _read_vision_upload(session_dir)
        if not metadata:
            raise VisionUploadSessionError(
                "upload_not_found", "视频续传任务不存在或已过期，请重新选择视频。", 404,
            )
        current_time = time.time() if now is None else now
        if current_time - float(metadata.get("updated_at", 0)) > _VISION_UPLOAD_TTL_SECONDS:
            raise VisionUploadSessionError(
                "upload_expired", "视频续传任务已过期，请重新选择视频。", 410,
            )
        offset = int(metadata.get("offset", 0))
        if requested_offset != offset:
            raise VisionUploadSessionError(
                "upload_offset_conflict", "上传进度已变化，请读取最新进度后继续。", 409,
            )
        total_size = int(metadata["size"])
        chunk_size = int(metadata["chunk_size"])
        if offset < 0 or offset >= total_size:
            raise VisionUploadSessionError(
                "upload_already_complete", "视频数据已全部上传。", 409,
            )
        expected_size = min(chunk_size, total_size - offset)
        if content_length != expected_size:
            raise VisionUploadSessionError(
                "invalid_chunk_size", "视频分块大小不正确，请重新上传当前分块。", 400,
            )

        part_path = session_dir / "upload.part"
        if not part_path.is_file() or part_path.stat().st_size < offset:
            raise VisionUploadSessionError(
                "upload_data_unavailable", "已上传的视频数据不完整，请重新选择视频。", 409,
            )
        if part_path.stat().st_size > offset:
            with part_path.open("r+b") as output:
                output.truncate(offset)

        staging_path = session_dir / "chunk.tmp"
        received = 0
        with staging_path.open("wb") as staging:
            while received < expected_size:
                data = stream.read(min(1024 * 1024, expected_size - received))
                if not data:
                    break
                received += len(data)
                staging.write(data)
        if received != expected_size:
            staging_path.unlink(missing_ok=True)
            raise VisionUploadSessionError(
                "invalid_chunk_size", "视频分块未完整到达，请重试。", 400,
            )

        with part_path.open("r+b") as output, staging_path.open("rb") as staging:
            output.seek(offset)
            shutil.copyfileobj(staging, output, length=1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
            output.truncate(offset + expected_size)
        staging_path.unlink(missing_ok=True)
        metadata["offset"] = offset + expected_size
        metadata["updated_at"] = current_time
        _write_vision_upload(session_dir, metadata)
        return {"upload_id": upload_id, "offset": metadata["offset"], "size": total_size}


def _vision_video_header_valid(path: Path, extension: str) -> bool:
    with path.open("rb") as source:
        header = source.read(16)
    return (
        (extension in {".mp4", ".mov"} and header[4:8] == b"ftyp")
        or (extension == ".avi" and header.startswith(b"RIFF") and header[8:12] == b"AVI ")
        or (extension == ".webm" and header.startswith(b"\x1aE\xdf\xa3"))
    )


def _cleanup_expired_vision_uploads(root: Path) -> None:
    if not root.is_dir():
        return
    now = time.time()
    for session_dir in root.iterdir():
        if not session_dir.is_dir() or not re.fullmatch(r"[a-f0-9]{32}", session_dir.name):
            continue
        try:
            with _lock_vision_upload(session_dir):
                metadata = _read_vision_upload(session_dir)
                updated_at = float((metadata or {}).get("updated_at", 0))
                expired = not updated_at or now - updated_at > _VISION_UPLOAD_TTL_SECONDS
            if expired:
                shutil.rmtree(session_dir, ignore_errors=True)
        except OSError:
            logger.info("跳过正在使用的影像续传会话清理: %s", session_dir.name)
