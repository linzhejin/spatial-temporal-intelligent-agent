"""Build the pinned, review-only OWL-ViT ONNX INT8 inference package.

The input checkpoint and output package stay outside Git. This build is
reproducible from a locally verified base checkpoint and produces the exact
artifact consumed by ``vision.construction_model_child``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vision.construction_model_child import (
    MODEL_BASE_REVISION, MODEL_BASE_SHA256, MODEL_FILES, MODEL_FILENAME,
    MODEL_REVISION, MODEL_SHA256, RUNTIME_VERSION, TOKENIZERS_VERSION,
    TRANSFORMERS_VERSION,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_base_checkpoint(model_dir: Path) -> None:
    weights = model_dir / "model.safetensors"
    if not weights.is_file() or sha256_file(weights) != MODEL_BASE_SHA256:
        raise ValueError("OWL-ViT 基模型权重与固定修订不一致")
    for filename, expected in MODEL_FILES.items():
        if filename == MODEL_FILENAME:
            continue
        path = model_dir / filename
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"OWL-ViT 基模型文件校验失败：{filename}")


def build_package(model_dir: Path, output_dir: Path) -> dict:
    model_dir = model_dir.resolve(strict=True)
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError("模型输出目录已存在，请另选一个新目录")
    _check_base_checkpoint(model_dir)

    import onnxruntime as ort
    if ort.__version__ != RUNTIME_VERSION:
        raise RuntimeError(
            f"模型导出环境需要 onnxruntime=={RUNTIME_VERSION}，当前为 {ort.__version__}"
        )
    if importlib.metadata.version("transformers") != TRANSFORMERS_VERSION:
        raise RuntimeError("模型导出环境的 Transformers 版本与固定环境不一致")
    if importlib.metadata.version("tokenizers") != TOKENIZERS_VERSION:
        raise RuntimeError("模型导出环境的 tokenizers 版本与固定环境不一致")
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.environ["USE_TORCH"] = "1"
    from optimum.exporters.onnx import main_export

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="owlvit-onnx-int8-", dir=output_dir.parent) as work:
        work_dir = Path(work)
        float_dir = work_dir / "float"
        package_dir = work_dir / "package"
        package_dir.mkdir()
        main_export(
            str(model_dir), output=str(float_dir), task="zero-shot-object-detection",
            opset=18, device="cpu", framework="pt", monolith=True,
            atol=2e-4, do_validation=True, local_files_only=True,
            trust_remote_code=False,
        )
        float_model = float_dir / "model.onnx"
        if not float_model.is_file():
            raise RuntimeError("OWL-ViT ONNX 导出未生成模型文件")
        quantized_model = package_dir / MODEL_FILENAME
        quantize_dynamic(
            str(float_model), str(quantized_model), weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"], per_channel=False,
        )
        for filename in MODEL_FILES:
            if filename == MODEL_FILENAME:
                continue
            shutil.copy2(model_dir / filename, package_dir / filename)
        artifact_hash = sha256_file(quantized_model)
        if artifact_hash != MODEL_SHA256:
            raise ValueError(
                "生成的 OWL-ViT INT8 文件哈希与项目固定值不一致："
                f"expected={MODEL_SHA256} actual={artifact_hash}"
            )
        session = ort.InferenceSession(str(quantized_model), providers=["CPUExecutionProvider"])
        input_names = {item.name for item in session.get_inputs()}
        output_names = {item.name for item in session.get_outputs()}
        if input_names != {"input_ids", "attention_mask", "pixel_values"} or not {
            "logits", "pred_boxes",
        }.issubset(output_names):
            raise ValueError("生成的 OWL-ViT INT8 接口与运行时约定不一致")
        manifest = {
            "schema": "whu-construction-owlvit-onnx-int8-v1",
            "model_revision": MODEL_REVISION,
            "base_model_revision": MODEL_BASE_REVISION,
            "base_model_sha256": MODEL_BASE_SHA256,
            "model_sha256": artifact_hash,
            "model_bytes": quantized_model.stat().st_size,
            "quantization": "ONNX Runtime dynamic QInt8 for MatMul and Gemm weights",
            "opset": 18,
            "runtime": f"onnxruntime=={RUNTIME_VERSION}",
            "transformers": f"transformers=={TRANSFORMERS_VERSION}",
            "tokenizers": f"tokenizers=={TOKENIZERS_VERSION}",
            "exporter": f"optimum-onnx=={importlib.metadata.version('optimum-onnx')}",
            "torch": str(torch.__version__),
            "license": "Apache-2.0",
            "model_card": "https://huggingface.co/google/owlvit-base-patch32",
            "input_names": sorted(input_names),
            "output_names": sorted(output_names),
            "review_only": True,
        }
        (package_dir / "model_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        package_dir.rename(output_dir)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="目录须包含固定修订的 OWL-ViT 权重和 tokenizer 文件")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="新模型包目录，已存在的目录不会被覆盖")
    args = parser.parse_args()
    manifest = build_package(args.model_dir, args.output_dir)
    print(json.dumps({"status": "built", **manifest}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
