"""Configurable paths for opt-in tests that use local research assets."""

from __future__ import annotations

import os
from pathlib import Path


def _resource_path(variable: str, *parts: str) -> Path:
    value = os.getenv(variable, "").strip()
    if not value:
        raise RuntimeError(f"运行真实资源测试前，请设置环境变量 {variable}。")

    root = Path(value).expanduser()
    if not root.is_absolute():
        raise RuntimeError(f"环境变量 {variable} 必须配置为绝对路径。")
    return root.joinpath(*parts)


def validation_resource(*parts: str) -> Path:
    return _resource_path("WHU_VALIDATION_ROOT", *parts)


def model_resource(*parts: str) -> Path:
    return _resource_path("WHU_MODELS_ROOT", *parts)


def experiment_resource(*parts: str) -> Path:
    return _resource_path("WHU_EXPERIMENT_ROOT", *parts)
