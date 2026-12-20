"""Isolated, local-only OWL-ViT INT8 proposals for human review.

The production artifact is exported from a pinned OWL-ViT checkpoint and run
through ONNX Runtime. Only the text tokenizer, Pillow, NumPy, and ONNX Runtime
are loaded in the child, keeping PyTorch out of the worker's memory budget.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

QUERIES = [
    "a photo of a construction barrier", "a photo of a traffic cone",
    "a photo of caution tape", "a photo of road construction",
    "a photo of construction materials",
]
MODEL_BASE_REVISION = "google/owlvit-base-patch32@cbc355fb364588351c5d51c7f74465e8e7ec6f72"
MODEL_BASE_SHA256 = "4dbe0399f0b7d7c8dddf1535a98769cc30743bebc877aea681998c8d984ce52b"
RUNTIME_VERSION = "1.23.2"
TRANSFORMERS_VERSION = "4.57.6"
TOKENIZERS_VERSION = "0.22.2"
MODEL_REVISION = (MODEL_BASE_REVISION + f"+onnx-dynamic-int8-ort{RUNTIME_VERSION}-opset18"
                  + f"-transformers{TRANSFORMERS_VERSION}-tokenizers{TOKENIZERS_VERSION}")
MODEL_SHA256 = "2daaacc4d08dde09c55d71944929c68859a9e52076156252fe68d720080924cb"
MODEL_FILENAME = "model.int8.onnx"
MODEL_FILES = {
    MODEL_FILENAME: MODEL_SHA256,
    "config.json": "b5934e0d2933194b8a85f93674e577feaa1a1ba2dc1d143b2d5e5305ff7a9d7c",
    "preprocessor_config.json": "2010d320cd2c68a8bb1de69aaa8f89daf173ef17cc22a30e4baf44b2f0e9bb6e",
    "tokenizer_config.json": "da35aceebeda2adf44094a5867940b09379323b9390fa9197b57044e106bfb6e",
    "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "special_tokens_map.json": "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
}
INPUT_NAMES = {"input_ids", "attention_mask", "pixel_values"}


def _verify_model_files(model_dir, expected=None):
    files = MODEL_FILES if expected is None else expected
    for name, expected_hash in files.items():
        path = Path(model_dir) / name
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as error:
            raise ValueError("施工候选模型文件缺失或无法读取") from error
        if digest.hexdigest() != expected_hash:
            raise ValueError("施工候选模型文件与固定版本不一致")


def _decode_predictions(logits, boxes, *, width, height, threshold=0.1, limit=100):
    """Convert one ONNX batch to source-image pixel boxes and text labels."""
    import numpy as np

    scores_input = np.asarray(logits)
    boxes_input = np.asarray(boxes)
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, int) or not isinstance(height, int)
            or width <= 0 or height <= 0
            or scores_input.ndim != 3 or scores_input.shape[0] != 1
            or scores_input.shape[2] != len(QUERIES)
            or boxes_input.shape != (1, scores_input.shape[1], 4)
            or not np.isfinite(scores_input).all() or not np.isfinite(boxes_input).all()):
        raise ValueError("施工检测结果格式无效")
    if not 0 <= threshold <= 1 or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("施工检测结果筛选参数无效")

    raw_logits = scores_input[0]
    row_max = raw_logits.max(axis=-1)
    scores = 1.0 / (1.0 + np.exp(-np.clip(row_max, -80.0, 80.0)))
    labels = raw_logits.argmax(axis=-1)
    centers = boxes_input[0]
    center_x, center_y, box_width, box_height = centers.T
    corners = np.column_stack((center_x - box_width / 2, center_y - box_height / 2,
                               center_x + box_width / 2, center_y + box_height / 2))
    corners *= np.asarray([width, height, width, height], dtype=np.float32)
    selected = np.flatnonzero(scores > threshold)
    selected = selected[np.argsort(scores[selected])[::-1]][:limit]
    return [{"label": QUERIES[int(labels[index])], "score": float(scores[index]),
             "box": [float(value) for value in corners[index]]} for index in selected]


def _preprocess_image(media_path, model_dir, *, max_frame_pixels):
    """Prepare pinned OWL-ViT RGB input without importing the PyTorch stack."""
    import numpy as np
    from PIL import Image, ImageOps
    from transformers import CLIPTokenizer

    try:
        image_config = json.loads((Path(model_dir) / "preprocessor_config.json").read_text(encoding="utf-8"))
        size = image_config["size"]
        if (not isinstance(size, list) or len(size) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) or value != 768 for value in size)
                or image_config.get("resample") != 3
                or image_config.get("do_center_crop") is not False
                or image_config.get("do_rescale", True) is not True
                or image_config.get("do_normalize") is not True):
            raise ValueError("施工模型图像预处理配置与固定版本不一致")
        mean = np.asarray(image_config["image_mean"], dtype=np.float32)
        std = np.asarray(image_config["image_std"], dtype=np.float32)
        if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("施工模型图像归一化参数无效")
        with Image.open(media_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > int(max_frame_pixels):
                raise ValueError("影像分辨率超出限制")
            resized = image.resize((size[1], size[0]), resample=Image.Resampling.BICUBIC)
            pixels = np.asarray(resized, dtype=np.float32) / 255.0
        pixel_values = ((pixels - mean) / std).transpose(2, 0, 1)[None, ...]
        pixel_values = np.ascontiguousarray(pixel_values, dtype=np.float32)
        tokenizer = CLIPTokenizer.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False,
        )
        text = tokenizer(QUERIES, padding="max_length", max_length=16, truncation=True,
                         return_tensors="np")
        inputs = {
            "input_ids": np.ascontiguousarray(text["input_ids"], dtype=np.int64),
            "attention_mask": np.ascontiguousarray(text["attention_mask"], dtype=np.int64),
            "pixel_values": pixel_values,
        }
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("施工图片预处理失败") from error
    return width, height, inputs


def main(request_path):
    # This module is also imported by the worker parent for pinned identities.
    # Set the flag only in the isolated child before Transformers is imported.
    os.environ["USE_TORCH"] = "0"
    import onnxruntime as ort
    import tokenizers
    import transformers

    if ort.__version__ != RUNTIME_VERSION:
        raise RuntimeError("施工候选推理运行时版本与固定环境不一致")
    if (transformers.__version__ != TRANSFORMERS_VERSION
            or tokenizers.__version__ != TOKENIZERS_VERSION):
        raise RuntimeError("施工候选分词环境与固定版本不一致")

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    model_dir = Path(request["model_dir"])
    _verify_model_files(model_dir)
    width, height, inputs = _preprocess_image(
        request["media_path"], model_dir,
        max_frame_pixels=int(request["max_frame_pixels"]),
    )
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    session_options.enable_mem_pattern = False
    session = ort.InferenceSession(
        str(model_dir / MODEL_FILENAME), sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    input_names = {item.name for item in session.get_inputs()}
    if input_names != INPUT_NAMES:
        raise ValueError("施工模型输入接口与固定版本不一致")
    output_names = [item.name for item in session.get_outputs()]
    if not {"logits", "pred_boxes"}.issubset(output_names):
        raise ValueError("施工模型输出接口与固定版本不一致")
    raw = dict(zip(output_names, session.run(None, inputs)))
    predictions = _decode_predictions(raw["logits"], raw["pred_boxes"], width=width, height=height)
    result = {"model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
              "model_base_sha256": MODEL_BASE_SHA256, "width": width, "height": height,
              "runtime_version": ort.__version__,
              "transformers_version": transformers.__version__,
              "tokenizers_version": tokenizers.__version__,
              "runtime_backend": "onnxruntime-cpu-dynamic-int8",
              "torch_imported": "torch" in sys.modules, "predictions": predictions}
    Path(request["response_path"]).write_text(json.dumps(
        {"status": "ok", "result": result}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
