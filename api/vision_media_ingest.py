"""Stream and validate media submitted to the administrator vision API."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".webm"})
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class StoredVisionMedia:
    size: int
    sha256: str


def store_uploaded_vision_media(
    stream: BinaryIO,
    target: Path,
    extension: str,
    *,
    max_bytes: int,
) -> StoredVisionMedia:
    """Write an upload incrementally, enforce its size, and validate its header."""
    digest = hashlib.sha256()
    size = 0
    with target.open("wb") as output:
        while True:
            chunk = stream.read(_CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise OverflowError
            digest.update(chunk)
            output.write(chunk)

    if not size:
        raise ValueError("上传文件为空。")

    with target.open("rb") as source:
        header = source.read(16)
    if not _valid_media_header(extension, header):
        raise ValueError("文件内容与扩展名不匹配，或影像文件已损坏。")

    return StoredVisionMedia(size=size, sha256=digest.hexdigest())


def _valid_media_header(extension: str, header: bytes) -> bool:
    if extension in IMAGE_EXTENSIONS:
        return (
            header.startswith(b"\xff\xd8\xff")
            or header.startswith(b"\x89PNG\r\n\x1a\n")
            or (header.startswith(b"RIFF") and header[8:12] == b"WEBP")
        )
    if extension in VIDEO_EXTENSIONS:
        return (
            header[4:8] == b"ftyp"
            or (header.startswith(b"RIFF") and header[8:12] == b"AVI ")
            or header.startswith(b"\x1aE\xdf\xa3")
        )
    return False
