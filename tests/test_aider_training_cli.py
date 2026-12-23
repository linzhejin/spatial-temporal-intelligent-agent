from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "vision" / "train_aider.py"


def test_aider_training_help_is_available_without_model_runtime_dependencies():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )

    assert result.returncode == 0, result.stderr
    assert "--dataset-root" in result.stdout
    assert "--manifest" in result.stdout
    assert "--output-dir" in result.stdout
