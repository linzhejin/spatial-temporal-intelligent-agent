from __future__ import annotations

import hashlib
import io

import pytest

from api.vision_media_ingest import store_uploaded_vision_media


@pytest.mark.parametrize(
    ("extension", "payload"),
    [
        (".jpg", b"\xff\xd8\xffjpeg-data"),
        (".png", b"\x89PNG\r\n\x1a\nimage-data"),
        (".webp", b"RIFF0000WEBPimage-data"),
        (".mp4", b"\x00\x00\x00\x18ftypisom-video"),
        (".avi", b"RIFF0000AVI video-data"),
        (".webm", b"\x1aE\xdf\xa3video-data"),
    ],
)
def test_store_uploaded_media_writes_supported_image_and_video_headers(
    tmp_path, extension, payload,
):
    target = tmp_path / f"upload{extension}"

    result = store_uploaded_vision_media(
        io.BytesIO(payload), target, extension, max_bytes=len(payload),
    )

    assert target.read_bytes() == payload
    assert result.size == len(payload)
    assert result.sha256 == hashlib.sha256(payload).hexdigest()


def test_store_uploaded_media_rejects_empty_upload(tmp_path):
    with pytest.raises(ValueError, match="上传文件为空"):
        store_uploaded_vision_media(
            io.BytesIO(b""), tmp_path / "empty.png", ".png", max_bytes=10,
        )


def test_store_uploaded_media_rejects_upload_over_limit(tmp_path):
    with pytest.raises(OverflowError):
        store_uploaded_vision_media(
            io.BytesIO(b"\x89PNG\r\n\x1a\nmore"),
            tmp_path / "large.png",
            ".png",
            max_bytes=8,
        )


def test_store_uploaded_media_rejects_header_mismatch(tmp_path):
    with pytest.raises(ValueError, match="文件内容与扩展名不匹配"):
        store_uploaded_vision_media(
            io.BytesIO(b"text payload"), tmp_path / "broken.mp4", ".mp4", max_bytes=100,
        )
