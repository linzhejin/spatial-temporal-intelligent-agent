"""Run pytest with an isolated, per-invocation temporary directory."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main() -> int:
    project_root = Path(__file__).resolve().parents[2]
    with_frozen_replay = "--with-frozen-replay" in sys.argv[1:]
    pytest_args = [arg for arg in sys.argv[1:] if arg != "--with-frozen-replay"]
    temp_parent = project_root / "tmp" / "pytest-runs"
    temp_parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="pytest-run-", dir=temp_parent) as base_temp:
        command = [
            sys.executable, "-m", "pytest", *pytest_args, "--basetemp", base_temp,
        ]
        current_result = subprocess.run(command, cwd=project_root, check=False)

    if not with_frozen_replay:
        return current_result.returncode

    print("\n=== Historical frozen-input replay ===", flush=True)
    replay_command = [
        sys.executable,
        str(project_root / "scripts" / "validate" / "replay_frozen_experiment_tests.py"),
    ]
    replay_result = subprocess.run(replay_command, cwd=project_root, check=False)
    print(
        "\nCombined validation summary: "
        f"current pytest exit={current_result.returncode}, "
        f"frozen replay exit={replay_result.returncode}",
        flush=True,
    )
    return 1 if current_result.returncode or replay_result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
