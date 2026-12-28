from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
RECORDS_PATH = HERE / "records.jsonl"
LABELS_PATH = HERE / "audit_labels.jsonl"
MANIFEST_PATH = HERE / "manifest.json"
BANNED_RECORD_KEYS = {
    "raw_text", "source_excerpt", "image_path", "image_bytes", "personal_name",
}


def _jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}:{line_number}: each row must be an object")
        rows.append(value)
    return rows


def _matches(record: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if key == "road_hint_contains":
            if value not in str(record.get("road_hint") or ""):
                return False
        elif record.get(key) != value:
            return False
    return True


def verify() -> dict:
    records = _jsonl(RECORDS_PATH)
    labels = _jsonl(LABELS_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not records or not labels:
        raise ValueError("records and audit labels must both contain data")
    if len(records) != manifest.get("record_count"):
        raise ValueError("record_count does not match records.jsonl")
    digest = hashlib.sha256(RECORDS_PATH.read_bytes()).hexdigest()
    if digest != manifest.get("records_sha256"):
        raise ValueError("records.jsonl hash does not match manifest")

    ids = [row.get("record_id") for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("record_id values must be unique")
    source_ids = {row.get("source_id") for row in records}
    group_ids = {row.get("source_group_id") for row in records}
    if source_ids != group_ids:
        raise ValueError("source groups must not cross source IDs")
    if {row.get("split") for row in records} != {"development"}:
        raise ValueError("all records must remain in the development split")

    for row in records:
        if BANNED_RECORD_KEYS.intersection(row):
            raise ValueError(f"raw or personal content is not allowed in records: {row['record_id']}")
        parsed = urlparse(str(row.get("source_url") or ""))
        allowed_hosts = {
            "www.whu.edu.cn": "/info/5231/",
            "service.whu.edu.cn": "/info/1009/",
        }
        if (parsed.scheme != "https" or parsed.hostname not in allowed_hosts
                or not parsed.path.startswith(allowed_hosts[parsed.hostname])):
            raise ValueError(f"unsupported source URL: {row.get('source_url')}")
        if row.get("is_ground_truth") is not False:
            raise ValueError(f"parser output cannot be marked as ground truth: {row['record_id']}")
        if row.get("edge_binding_status") != "unresolved":
            raise ValueError(f"edge binding must stay unresolved in this package: {row['record_id']}")
        if row.get("raw_source_text_included") is not False:
            raise ValueError(f"full source text must not be copied: {row['record_id']}")
        if not row.get("road_hint"):
            raise ValueError(f"road hint is empty: {row['record_id']}")
        for field in ("blocked_modes", "affected_modes"):
            if not isinstance(row.get(field), list):
                raise ValueError(f"{field} must be a list: {row['record_id']}")

    checked = set()
    label_ids = set()
    for label in labels:
        label_id = label.get("label_id")
        if not label_id or label_id in label_ids:
            raise ValueError("audit label IDs must be present and unique")
        label_ids.add(label_id)
        if label.get("split") != "development" or label.get("independent_test") is not False:
            raise ValueError(f"label must be explicitly marked development-only: {label_id}")
        if label.get("source_id") not in source_ids:
            raise ValueError(f"unknown source group in label: {label_id}")
        subset = [row for row in records if row.get("source_id") == label["source_id"]]
        matches = [row for row in subset if _matches(row, label.get("expected") or {})]
        if len(matches) != 1:
            raise ValueError(
                f"{label_id} matched {len(matches)} parser records, expected exactly one"
            )
        checked.add(label_id)

    if manifest.get("manual_audit_label_count") != len(labels):
        raise ValueError("manual_audit_label_count does not match audit_labels.jsonl")
    if manifest.get("split_policy", {}).get("held_out_test_set") != "not_created":
        raise ValueError("the manifest must not claim a held-out set")

    return {
        "records": len(records),
        "source_pages": len(source_ids),
        "manually_checked_fields": len(checked),
        "development_only": True,
        "held_out_test_set": False,
        "records_sha256": digest,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
