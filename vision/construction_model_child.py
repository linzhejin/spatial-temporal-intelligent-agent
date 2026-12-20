"""Isolated local-only OWL-ViT inference for construction-object proposals."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

QUERIES = [
    "a photo of a construction barrier", "a photo of a traffic cone",
    "a photo of caution tape", "a photo of road construction",
    "a photo of construction materials",
]
MODEL_SHA256 = "4dbe0399f0b7d7c8dddf1535a98769cc30743bebc877aea681998c8d984ce52b"
MODEL_REVISION = "google/owlvit-base-patch32@cbc355fb364588351c5d51c7f74465e8e7ec6f72"
MODEL_FILES = {
    "model.safetensors": MODEL_SHA256,
    "config.json": "b5934e0d2933194b8a85f93674e577feaa1a1ba2dc1d143b2d5e5305ff7a9d7c",
    "preprocessor_config.json": "2010d320cd2c68a8bb1de69aaa8f89daf173ef17cc22a30e4baf44b2f0e9bb6e",
    "tokenizer_config.json": "da35aceebeda2adf44094a5867940b09379323b9390fa9197b57044e106bfb6e",
    "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "special_tokens_map.json": "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
}


def _verify_model_files(model_dir, expected=None):
    for name, expected_hash in (MODEL_FILES if expected is None else expected).items():
        digest = hashlib.sha256()
        with (model_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError("施工候选模型文件与固定版本不一致")


def main(request_path):
    import torch
    from PIL import Image, ImageOps
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    model_dir = Path(request["model_dir"])
    _verify_model_files(model_dir)
    torch.set_num_threads(2)
    # Use the pinned vocab and merges files, not an unverified optional
    # tokenizer.json that could be present alongside the model.
    processor = OwlViTProcessor.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_fast=False,
    )
    model = OwlViTForObjectDetection.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
    ).eval()
    with Image.open(request["media_path"]) as source:
        if source.width * source.height > int(request["max_frame_pixels"]):
            raise ValueError("影像分辨率超出限制")
        image = ImageOps.exif_transpose(source).convert("RGB").copy()
    inputs = processor(text=[QUERIES], images=image, return_tensors="pt")
    with torch.inference_mode():
        output = model(**inputs)
    found = processor.post_process_object_detection(
        outputs=output, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.1,
    )[0]
    detections = sorted(zip(found["scores"].tolist(), found["labels"].tolist(),
                            found["boxes"].tolist()), reverse=True)[:100]
    result = {"model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
              "width": image.width, "height": image.height,
              "predictions": [{"label": QUERIES[label], "score": score, "box": box}
                              for score, label, box in detections if 0 <= label < len(QUERIES)]}
    Path(request["response_path"]).write_text(json.dumps(
        {"status": "ok", "result": result}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
