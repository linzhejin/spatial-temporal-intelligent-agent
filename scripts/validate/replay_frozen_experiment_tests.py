"""Replay historical experiment checks against their pinned source snapshots.

The current production POI/configuration files intentionally move forward. This
runner keeps old experiment inputs in temporary Git clones so historical tests
can be reproduced without replacing the working tree or editing old manifests.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_INPUTS = (
    ("cb66b18dc02d", "config.py", "6b9f302b3fb9d75f056823fc1f7474665e385bb904ed8fef91602b3451033285"),
    ("1051f5992c2b", "data/pois.json", "30cb2e9a20b6bdd69ff76d7e1bcb9943f5bc6ef6df96c67723c4c2d465529bbf"),
    ("9819e3076579", "requirements.txt", "24a56414e6e0a91da9f96c8d049db1db0e6ee28bce11a8e451a9b4d2239884f3"),
)
COMPLEX_POI = Path("tests/fixtures/historical/complex_multiturn_pois.json")
COMPLEX_POI_SHA256 = "83765ab06f4dc63c1bbdda65d1d807348e9130533e160947d649d9aad7d92e67"
CONTROLLED_TESTS = (
    "tests/test_controlled_event_pilot.py",
    "tests/test_controlled_event_replay_v2.py",
    "tests/test_controlled_event_replay_v3_run.py",
    "tests/test_controlled_multi_turn_replay.py",
    "tests/test_controlled_recommendation_pilot.py",
    "tests/test_controlled_recommendation_replay.py",
    "tests/test_controlled_route_replay.py",
)
COMPLEX_TESTS = (
    "tests/test_complex_multiturn_dev.py::test_time_only_supplement_has_a_bound_independent_graph_witness",
    "tests/test_complex_multiturn_dev.py::test_audit_does_not_accept_route_for_an_ambiguous_destination",
    "tests/test_complex_multiturn_dev.py::test_audit_checks_activity_state_when_a_search_returns_empty",
    "tests/test_complex_multiturn_dev.py::test_audit_recovers_an_explicit_null_from_a_saved_bound_task_result",
    "tests/test_complex_multiturn_dev.py::test_audit_treats_a_failed_candidate_time_witness_as_failure",
    "tests/test_complex_multiturn_dev.py::test_frozen_sources_survive_git_newline_settings",
)


def _sha256(data: bytes, *, normalize_crlf: bool = False) -> str:
    if normalize_crlf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _git_blob(revision: str, relative_path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{revision}:{relative_path}"], cwd=ROOT,
        check=True, capture_output=True,
    )
    return result.stdout


def _clone(parent: Path, name: str) -> Path:
    destination = parent / name
    subprocess.run(
        ["git", "clone", "--local", "--no-hardlinks", str(ROOT), str(destination)],
        check=True, capture_output=True, text=True,
    )
    return destination


def _run_group(repo: Path, scratch: Path, name: str, tests: tuple[str, ...]) -> bool:
    basetemp = scratch / f"pytest-{name}"
    command = [sys.executable, "-m", "pytest", "--basetemp", str(basetemp), "-q", *tests]
    print(f"\n[{name}] {' '.join(command[2:])}", flush=True)
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")
    return result.returncode == 0


def main() -> int:
    fixture = ROOT / COMPLEX_POI
    if _sha256(fixture.read_bytes()) != COMPLEX_POI_SHA256:
        raise SystemExit(f"historical complex POI fixture hash mismatch: {fixture}")

    with tempfile.TemporaryDirectory(prefix="campus-frozen-replay-") as temp_name:
        scratch = Path(temp_name)
        controlled = _clone(scratch, "controlled")
        for revision, relative_path, expected_hash in CONTROLLED_INPUTS:
            content = _git_blob(revision, relative_path)
            if _sha256(content, normalize_crlf=True) != expected_hash:
                raise SystemExit(f"historical source hash mismatch: {revision}:{relative_path}")
            destination = controlled / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)

        complex_repo = _clone(scratch, "complex-multiturn")
        shutil.copyfile(fixture, complex_repo / "data/pois.json")
        subprocess.run(
            ["git", "add", "--", "data/pois.json"], cwd=complex_repo,
            check=True, capture_output=True,
        )

        controlled_ok = _run_group(controlled, scratch, "controlled", CONTROLLED_TESTS)
        complex_ok = _run_group(complex_repo, scratch, "complex-multiturn", COMPLEX_TESTS)

    print("\nHistorical inputs were tested in temporary clones and were not written to the working tree.")
    return 0 if controlled_ok and complex_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
