"""Run pytest with an isolated, per-invocation temporary directory."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main() -> int:
    project_root = Path(__file__).resolve().parents[2]
    temp_parent = project_root / "tmp" / "pytest-runs"
    temp_parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="pytest-run-", dir=temp_parent) as base_temp:
        command = [
            sys.executable, "-m", "pytest", *sys.argv[1:], "--basetemp", base_temp,
        ]
        return subprocess.run(command, cwd=project_root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
