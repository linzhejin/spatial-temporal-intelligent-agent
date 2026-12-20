"""Screen a frozen open-vocabulary detector on existing field photographs.

This is exploratory and never publishes events. The four photos were selected
before running; model boxes are unverified proposals, not incident truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import OwlViTForObjectDetection, OwlViTProcessor

from vision.construction_candidates import construction_candidates


QUERIES = [
    "a photo of a construction barrier",
    "a photo of a traffic cone",
    "a photo of caution tape",
    "a photo of road construction",
    "a photo of construction materials",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    processor = OwlViTProcessor.from_pretrained(args.model, local_files_only=True)
    model = OwlViTForObjectDetection.from_pretrained(args.model, local_files_only=True).eval()
    rows = []
    for path in args.images:
        started = time.monotonic()
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").copy()
        inputs = processor(text=[QUERIES], images=image, return_tensors="pt")
        with torch.inference_mode():
            output = model(**inputs)
        detected = processor.post_process_object_detection(
            outputs=output, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.1,
        )[0]
        ranked = sorted(zip(detected["scores"].tolist(), detected["labels"].tolist(),
                            detected["boxes"].tolist()), reverse=True)[:20]
        proposals = construction_candidates(
            [{"label": QUERIES[label], "score": score, "box": box}
             for score, label, box in ranked],
            width=image.width, height=image.height,
            model_revision="google/owlvit-base-patch32@cbc355fb364588351c5d51c7f74465e8e7ec6f72",
        )
        rows.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "seconds": round(time.monotonic() - started, 2),
                     "review_candidates": proposals,
                     "boxes": [{"label": QUERIES[label], "score": round(score, 5),
                                "xyxy": [round(value, 1) for value in box]}
                               for score, label, box in ranked]})
        print(json.dumps({"name": path.name, "seconds": rows[-1]["seconds"],
                          "boxes": rows[-1]["boxes"][:5]}, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with (args.model / "model.safetensors").open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    args.output.write_text(json.dumps({"scope": "exploratory_not_independent_not_for_publication",
        "model": "google/owlvit-base-patch32@cbc355fb364588351c5d51c7f74465e8e7ec6f72",
        "model_sha256": digest.hexdigest(),
        "queries": QUERIES, "threshold": 0.1, "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
