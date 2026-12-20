"""Local OCR input validation and output handling for official notices."""
from __future__ import annotations

import base64
import hashlib
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from spatial import notice_ocr


def _png_data_url(*, size=(320, 120)):
    image = Image.new("RGB", size, "white")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def test_decode_data_url_validates_and_returns_original_media():
    data_url = _png_data_url()

    image_bytes, mime_type, image_array = notice_ocr.decode_notice_image(data_url)

    assert image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert mime_type == "image/png"
    assert image_array.shape == (120, 320, 3)


@pytest.mark.parametrize("data_url", [
    "https://example.org/notice.png",
    "data:image/png;base64,%%%",
    "data:image/svg+xml;base64,PHN2Zy8+",
    "data:image/png;base64," + base64.b64encode(b"not an image").decode("ascii"),
])
def test_decode_rejects_unsupported_or_invalid_images(data_url):
    with pytest.raises(notice_ocr.NoticeImageInvalid):
        notice_ocr.decode_notice_image(data_url)


def test_decode_rejects_oversized_images_before_decoding(monkeypatch):
    monkeypatch.setattr(notice_ocr, "MAX_IMAGE_BYTES", 32)
    data_url = "data:image/png;base64," + base64.b64encode(b"x" * 33).decode("ascii")

    with pytest.raises(notice_ocr.NoticeImageInvalid, match="8MB"):
        notice_ocr.decode_notice_image(data_url)


def test_model_files_are_checked_against_pinned_hashes(tmp_path, monkeypatch):
    files = {"det.onnx": b"detector", "rec.onnx": b"recognizer"}
    hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()}
    for name, payload in files.items():
        (tmp_path / name).write_bytes(payload)
    monkeypatch.setattr(notice_ocr, "MODEL_SHA256", hashes)

    assert notice_ocr._model_files_verified(tmp_path) is True
    (tmp_path / "rec.onnx").write_bytes(b"changed")
    assert notice_ocr._model_files_verified(tmp_path) is False


def test_recognize_returns_text_lines_without_presenting_scores_as_accuracy(monkeypatch):
    import config

    class FakeEngine:
        def __call__(self, image):
            assert image.shape == (120, 320, 3)
            return SimpleNamespace(txts=("自强大道施工通知", "封闭时间：8时至18时"),
                                   scores=(0.98, 0.92))

    monkeypatch.setattr(config, "NOTICE_OCR_ENABLED", True, raising=False)
    monkeypatch.setattr(notice_ocr, "_get_engine", lambda: FakeEngine())

    result = notice_ocr.recognize_notice_image(_png_data_url())

    assert result.text == "自强大道施工通知\n封闭时间：8时至18时"
    assert result.lines == ("自强大道施工通知", "封闭时间：8时至18时")
    assert result.scores == (0.98, 0.92)


def test_recognize_file_reads_a_validated_local_image(monkeypatch, tmp_path):
    import config

    image_path = tmp_path / "field.jpg"
    Image.new("RGB", (320, 120), "white").save(image_path, format="JPEG")

    class FakeEngine:
        def __call__(self, image):
            assert image.shape == (120, 320, 3)
            return SimpleNamespace(txts=("道路施工告示",), scores=(0.81,))

    monkeypatch.setattr(config, "NOTICE_OCR_ENABLED", True, raising=False)
    monkeypatch.setattr(notice_ocr, "_get_engine", lambda: FakeEngine())

    result = notice_ocr.recognize_notice_file(image_path)

    assert result.text == "道路施工告示"
    assert result.lines == ("道路施工告示",)


@pytest.mark.parametrize("payload", [b"not an image", b""])
def test_recognize_file_rejects_invalid_local_images(tmp_path, payload):
    image_path = tmp_path / "bad.png"
    image_path.write_bytes(payload)

    with pytest.raises(notice_ocr.NoticeImageInvalid):
        notice_ocr.recognize_notice_file(image_path)


def test_recognize_rejects_disabled_ocr(monkeypatch):
    import config

    monkeypatch.setattr(config, "NOTICE_OCR_ENABLED", False, raising=False)

    with pytest.raises(notice_ocr.NoticeOCRUnavailable):
        notice_ocr.recognize_notice_image(_png_data_url())
