"""Offline exploratory screening, not a field-validated production model.

Use a local, separately installed Transformers/ONNX environment and the pinned
SmolVLM-500M ONNX model. Inputs are existing field photographs; no network or
model download is performed. Answers are image-level and never create events.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from transformers import AutoConfig, AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((args.model / "download_manifest.json").read_text(encoding="utf-8"))
    for name, (size, expected) in manifest["files"].items():
        path = args.model / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size != size or digest != expected:
            raise ValueError(f"model manifest mismatch: {name}")
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
                                               size={"longest_edge": 512})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    sessions = {name: ort.InferenceSession(str(args.model / path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
                for name, path in (("vision", "onnx/vision_encoder_q4.onnx"),
                                   ("embed", "onnx/embed_tokens_int8.onnx"),
                                   ("decoder", "onnx/decoder_model_merged_q4.onnx"))}
    question = ("Does this photo show road or sidewalk construction work, barriers, "
                "or road repair? Answer YES, NO, or UNCERTAIN.")
    rows = []
    for path in args.images:
        started = time.monotonic()
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB").copy()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="np")
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        position_ids = np.cumsum(attention_mask, axis=-1)
        cache = {f"past_key_values.{layer}.{kv}": np.zeros(
            [input_ids.shape[0], model_config.text_config.num_key_value_heads, 0,
             model_config.text_config.head_dim], dtype=np.float32)
            for layer in range(model_config.text_config.num_hidden_layers) for kv in ("key", "value")}
        features = sessions["vision"].run(["image_features"], {
            "pixel_values": inputs["pixel_values"],
            "pixel_attention_mask": inputs["pixel_attention_mask"].astype(np.bool_),
        })[0]
        tokens = []
        for index in range(16):
            embeds = sessions["embed"].run(None, {"input_ids": input_ids})[0]
            if index == 0:
                embeds[inputs["input_ids"] == model_config.image_token_id] = features.reshape(-1, features.shape[-1])
            logits, *present = sessions["decoder"].run(None, {
                "inputs_embeds": embeds, "attention_mask": attention_mask,
                "position_ids": position_ids, **cache,
            })
            input_ids = logits[:, -1].argmax(-1, keepdims=True)
            attention_mask = np.ones_like(input_ids)
            position_ids = position_ids[:, -1:] + 1
            for j, key in enumerate(cache):
                cache[key] = present[j]
            token = int(input_ids[0, 0])
            tokens.append(token)
            if token == model_config.text_config.eos_token_id:
                break
        answer = processor.decode(tokens, skip_special_tokens=True).strip()
        match = re.match(r"^\s*(YES|NO|UNCERTAIN)\b", answer, re.I)
        rows.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "answer": answer, "parsed": match.group(1).lower() if match else "other",
                     "seconds": round(time.monotonic() - started, 2)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scope": "exploratory_not_independent_not_for_publication",
        "model_revision": manifest["revision"], "question": question, "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
