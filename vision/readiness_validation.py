"""Shared file, metric, and report validation for field-readiness audits."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_file(path: Path | None, field: str, issues: list[str]) -> tuple[dict | None, str | None]:
    if path is None:
        return None, None
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        issues.append(f"{field}: {error}")
        return None, None
    if not isinstance(value, dict):
        issues.append(f"{field}: JSON root must be an object")
        return None, None
    return value, hashlib.sha256(raw).hexdigest()


def _asset(path: Path | None, field: str, issues: list[str]) -> dict:
    if path is None:
        return {"status": "missing", "file": None, "sha256": None}
    try:
        resolved = Path(path).resolve(strict=True)
    except OSError:
        issues.append(f"{field}: file does not exist")
        return {"status": "invalid", "file": str(path), "sha256": None}
    if not resolved.is_file():
        issues.append(f"{field}: path is not a file")
        return {"status": "invalid", "file": str(resolved), "sha256": None}
    return {"status": "present", "file": str(resolved), "sha256": _sha256(resolved)}


def _count(row: object, field: str) -> int | None:
    if not isinstance(row, dict):
        return None
    value = row.get(field)
    return value if type(value) is int and value >= 0 else None


def _metric(row: object, field: str):
    if not isinstance(row, dict):
        return None
    value = row.get(field)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not 0 <= value <= 1):
        return None
    return float(value)


def _valid_cluster_interval(value: object, *, expected_group_count: int) -> bool:
    if not isinstance(value, dict):
        return False
    lower = _metric(value, "lower_95")
    upper = _metric(value, "upper_95")
    repetitions = value.get("bootstrap_repetitions")
    group_count = value.get("resampling_group_count")
    return bool(
        lower is not None and upper is not None and lower <= upper
        and type(group_count) is int and group_count == expected_group_count
        and type(repetitions) is int and repetitions >= 100
    )


def _report_check(
    report_path: Path | None,
    *,
    expected_task: str,
    manifest_sha256: str | None,
    model_hashes: dict[str, str | None],
) -> tuple[dict, dict | None]:
    issues: list[str] = []
    report, _ = _json_file(report_path, "report", issues)
    if report_path is None:
        return {"status": "missing", "file": None, "issues": []}, None
    if report is None:
        return {"status": "invalid", "file": str(report_path), "issues": issues}, None
    if report.get("task") != expected_task:
        issues.append("task")
    if manifest_sha256 is None or report.get("manifest_sha256") != manifest_sha256:
        issues.append("manifest_sha256")
    if expected_task == "campus_object_detection":
        if model_hashes.get("detector") is None or report.get("model_sha256") != model_hashes["detector"]:
            issues.append("model_sha256")
        if report.get("split") != "test" or not isinstance(report.get("groups"), dict):
            issues.append("test metrics")
    elif expected_task == "accident_event_detection":
        provenance = report.get("model_provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        if (model_hashes.get("detector") is None
                or provenance.get("detector_sha256") != model_hashes["detector"]):
            issues.append("detector_sha256")
        if (model_hashes.get("accident") is None
                or provenance.get("accident_model_sha256") != model_hashes["accident"]):
            issues.append("accident_model_sha256")
        if report.get("split") != "test" or not isinstance(report.get("event_metrics"), dict):
            issues.append("test metrics")
    else:
        provenance = report.get("model_provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        if (model_hashes.get("detector") is None
                or provenance.get("detector_sha256") != model_hashes["detector"]):
            issues.append("detector_sha256")
        for key, report_key in (("accident", "accident_model"), ("flood", "flood_model")):
            expected = model_hashes.get(key)
            if expected is not None:
                actual_record = provenance.get(report_key)
                actual = actual_record.get("sha256") if isinstance(actual_record, dict) else None
                if actual != expected:
                    issues.append(f"{report_key}.sha256")
        if report.get("split") != "test" or not isinstance(report.get("event_metrics"), dict):
            issues.append("test metrics")
    return {
        "status": "ready" if not issues else "invalid",
        "file": str(Path(report_path).resolve()),
        "sha256": _sha256(Path(report_path)),
        "issues": issues,
    }, report
