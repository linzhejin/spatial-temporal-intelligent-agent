"""Bounded local OCR for uploaded campus road-notice images."""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import threading
from dataclasses import dataclass
from pathlib import Path


MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
_SUPPORTED_MIME = {"image/png", "image/jpeg", "image/webp", "image/gif"}
_FORMAT_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
MODEL_SHA256 = {
    "PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
}
_ENGINE = None
_ENGINE_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


class NoticeImageInvalid(ValueError):
    """The uploaded data URL is unsupported, oversized, or not a valid image."""


class NoticeOCRUnavailable(RuntimeError):
    """Local OCR is disabled or its pinned model files are unavailable."""


class NoticeOCRFailed(RuntimeError):
    """The local OCR engine failed while reading a validated image."""


@dataclass(frozen=True)
class NoticeOCRResult:
    text: str
    lines: tuple[str, ...]
    scores: tuple[float, ...]


def decode_notice_image(data_url: str) -> tuple[bytes, str, object]:
    """Validate an image data URL and return original bytes, MIME, and RGB pixels."""
    if not isinstance(data_url, str):
        raise NoticeImageInvalid("截图格式无效，请选择 PNG、JPEG、WebP 或 GIF 图片。")
    header, separator, encoded = data_url.partition(",")
    if not separator or not header.lower().startswith("data:"):
        raise NoticeImageInvalid("截图必须是 PNG、JPEG、WebP 或 GIF 图片。")
    mime_type = header[5:].split(";", 1)[0].strip().lower()
    if mime_type not in _SUPPORTED_MIME or ";base64" not in header.lower():
        raise NoticeImageInvalid("截图格式不支持，请使用 PNG、JPEG、WebP 或 GIF 图片。")
    if not encoded or len(encoded) > (MAX_IMAGE_BYTES * 4 // 3 + 8):
        raise NoticeImageInvalid("截图过大，请压缩到 8MB 以内。")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise NoticeImageInvalid("截图数据无效，请重新选择图片。") from error
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise NoticeImageInvalid("截图过大或为空，请使用 8MB 以内的图片。")

    try:
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        with Image.open(io.BytesIO(raw)) as opened:
            actual_mime = _FORMAT_MIME.get(str(opened.format or "").upper())
            if actual_mime != mime_type:
                raise NoticeImageInvalid("截图的文件内容与图片格式标记不一致。")
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise NoticeImageInvalid("截图尺寸过大，请压缩后重试。")
            opened.seek(0)
            opened.load()
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            pixels = np.asarray(rgb, dtype=np.uint8)
    except NoticeImageInvalid:
        raise
    except Image.DecompressionBombError as error:
        raise NoticeImageInvalid("截图尺寸过大，请压缩后重试。") from error
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise NoticeImageInvalid("无法读取这张图片，请重新选择 PNG、JPEG、WebP 或 GIF 文件。") from error
    return raw, mime_type, pixels


def _get_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        import config

        try:
            from rapidocr import RapidOCR
        except ImportError as error:
            raise NoticeOCRUnavailable("本地通知识字组件未安装。") from error

        configured_dir = str(getattr(config, "NOTICE_OCR_MODEL_DIR", "") or "").strip()
        model_dir = Path(configured_dir).expanduser() if configured_dir else (
            Path(__import__("rapidocr").__file__).resolve().parent / "models"
        )
        if not _model_files_verified(model_dir):
            raise NoticeOCRUnavailable("本地通知识字模型文件未就绪，请完成部署初始化。")
        try:
            _ENGINE = RapidOCR(params={
                "Global.model_root_dir": str(model_dir.resolve()),
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": int(
                    getattr(config, "NOTICE_OCR_CPU_THREADS", 2)
                ),
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            })
        except Exception as error:
            raise NoticeOCRUnavailable("本地通知识字模型无法加载。") from error
        return _ENGINE


def _model_files_verified(model_dir: Path) -> bool:
    """Require the three model artifacts from the pinned RapidOCR release."""
    if not model_dir.is_dir():
        return False
    for filename, expected in MODEL_SHA256.items():
        path = model_dir / filename
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            return False
        if digest.hexdigest() != expected:
            return False
    return True


def recognize_notice_image(data_url: str) -> NoticeOCRResult:
    """Read notice text locally; OCR scores are retained only for diagnostics."""
    _, _, pixels = decode_notice_image(data_url)
    return recognize_notice_pixels(pixels)


def recognize_notice_file(image_path: str | Path) -> NoticeOCRResult:
    """Read text from one already-authorized local image file."""
    path = Path(image_path)
    try:
        size = path.stat().st_size
        if size <= 0 or size > MAX_IMAGE_BYTES:
            raise NoticeImageInvalid("图片为空或超过 8MB，无法读取现场文字。")
        raw = path.read_bytes()
    except NoticeImageInvalid:
        raise
    except OSError as error:
        raise NoticeImageInvalid("现场图片暂时无法读取。") from error

    try:
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError

        with Image.open(io.BytesIO(raw)) as opened:
            if str(opened.format or "").upper() not in _FORMAT_MIME:
                raise NoticeImageInvalid("现场图片格式不支持。")
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise NoticeImageInvalid("现场图片尺寸过大。")
            opened.seek(0)
            opened.load()
            pixels = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
    except NoticeImageInvalid:
        raise
    except Image.DecompressionBombError as error:
        raise NoticeImageInvalid("现场图片尺寸过大。") from error
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise NoticeImageInvalid("现场图片无法解码。") from error
    return recognize_notice_pixels(pixels)


def recognize_notice_pixels(pixels) -> NoticeOCRResult:
    """Run the local OCR model on already validated RGB pixels."""
    import config

    if not getattr(config, "NOTICE_OCR_ENABLED", True):
        raise NoticeOCRUnavailable("本地通知识字功能已关闭。")
    engine = _get_engine()
    try:
        with _INFERENCE_LOCK:
            output = engine(pixels)
    except Exception as error:
        raise NoticeOCRFailed("本地通知识字失败，请改用人工录入或重试。") from error
    raw_lines = getattr(output, "txts", None) or ()
    raw_scores = getattr(output, "scores", None) or ()
    lines = []
    scores = []
    for index, raw_line in enumerate(raw_lines[:100]):
        line = str(raw_line).strip()
        if not line:
            continue
        lines.append(line[:2000])
        if index < len(raw_scores):
            try:
                value = float(raw_scores[index])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                scores.append(round(max(0.0, min(1.0, value)), 4))
    lines = tuple(lines)
    return NoticeOCRResult(
        text="\n".join(lines)[:20_000],
        lines=lines,
        scores=tuple(scores),
    )
