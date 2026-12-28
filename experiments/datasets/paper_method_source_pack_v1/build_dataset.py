from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parent
RECORDS_PATH = OUTPUT_DIR / "records.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
LABELS_PATH = OUTPUT_DIR / "audit_labels.jsonl"

SOURCES = (
    ("WHU-2025-CONSTRUCTION", "https://www.whu.edu.cn/info/5231/256514.htm"),
    ("WHU-2025-MARATHON", "https://www.whu.edu.cn/info/5231/251264.htm"),
    ("WHU-2026-EXAM", "https://www.whu.edu.cn/info/5231/280604.htm"),
    ("WHU-2025-ORIENTATION", "https://www.whu.edu.cn/info/5231/257584.htm"),
    ("WHU-2023-HOMECOMING", "https://www.whu.edu.cn/info/5231/243654.htm"),
    ("WHU-2024-GRADUATION", "https://service.whu.edu.cn/info/1009/3797.htm"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_route_relevant(candidate: dict) -> bool:
    draft = candidate.get("draft") or {}
    return (
        draft.get("action") == "closure"
        or bool(draft.get("direction_hint"))
        or draft.get("binding_scope") in {"maneuver", "gate_access"}
    )


def build_dataset(*, overwrite: bool = False) -> dict:
    if not overwrite and (RECORDS_PATH.exists() or MANIFEST_PATH.exists()):
        raise FileExistsError(
            "Generated records already exist. Preserve them or pass --overwrite explicitly."
        )

    sys.path.insert(0, str(ROOT))
    from spatial.whu_public_notices import fetch_notice_candidates

    records = []
    source_counts = []
    for source_id, source_url in SOURCES:
        candidates = fetch_notice_candidates(source_url=source_url)
        relevant = [item for item in candidates if _is_route_relevant(item)]
        source_counts.append({
            "source_id": source_id,
            "source_url": source_url,
            "parsed_candidate_count": len(candidates),
            "route_relevant_record_count": len(relevant),
        })
        for index, item in enumerate(relevant, start=1):
            draft = item.get("draft") or {}
            records.append({
                "record_id": f"{source_id}-{index:03d}",
                "source_id": source_id,
                "source_group_id": source_id,
                "source_url": source_url,
                "source_kind": "official_public_notice",
                "source_summary": str(item.get("summary") or "")[:200],
                "published_at": item.get("reported_at"),
                "record_kind": "route_constraint_candidate",
                "split": "development",
                "extraction_status": "current_adapter_output",
                "manual_label_status": "selected_fields_in_audit_labels",
                "is_ground_truth": False,
                "historical_notice": True,
                "binding_scope": draft.get("binding_scope") or "unknown",
                "action": draft.get("action") or "",
                "road_hint": draft.get("road_hint") or "",
                "road_segments": draft.get("road_segments") or [],
                "direction_hint": draft.get("direction_hint") or "",
                "blocked_modes": draft.get("blocked_modes") or [],
                "affected_modes": draft.get("affected_modes") or [],
                "valid_from": item.get("valid_from"),
                "valid_to": item.get("valid_to"),
                "edge_binding_status": "unresolved",
                "raw_source_text_included": False,
            })

    if not records:
        raise RuntimeError("No route-relevant official notice records were extracted.")

    records_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in records
    )
    RECORDS_PATH.write_text(records_text, encoding="utf-8", newline="\n")
    label_count = len(_jsonl_rows(LABELS_PATH))
    built_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    local_manifest_path = ROOT / "datasets" / "campus_multisource_constraints_v1" / "manifest.json"
    local_manifest = None
    if local_manifest_path.exists():
        try:
            local_manifest = json.loads(local_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            local_manifest = None

    manifest = {
        "schema_version": "paper-method-source-pack-v1",
        "built_at_utc": built_at,
        "records_file": RECORDS_PATH.name,
        "records_sha256": _sha256(RECORDS_PATH),
        "record_count": len(records),
        "manual_audit_label_file": LABELS_PATH.name,
        "manual_audit_label_count": label_count,
        "split_policy": {
            "all_records": "development",
            "held_out_test_set": "not_created",
            "grouping_key": "source_group_id",
            "reason": "These official pages were used while developing and correcting the parser.",
        },
        "source_groups": source_counts,
        "local_supporting_assets": {
            "path_from_repo_root": "datasets/campus_multisource_constraints_v1",
            "status": "local_only_source_material_not_copied_into_this_pack",
            "record_count": (local_manifest or {}).get("counts", {}).get("records"),
            "source_documents": (local_manifest or {}).get("counts", {}).get("source_documents"),
            "embedded_media_references": (local_manifest or {}).get("counts", {}).get("embedded_media_references"),
            "model_output_images": (local_manifest or {}).get("counts", {}).get("model_output_images"),
            "traffic_road_records": (local_manifest or {}).get("counts", {}).get("traffic_road_records"),
            "simulation_scenarios": (local_manifest or {}).get("counts", {}).get("simulation_scenarios"),
            "manifest_sha256": _sha256(local_manifest_path) if local_manifest_path.exists() else None,
        },
        "interpretation": {
            "records_are_parser_outputs": True,
            "records_are_route_ground_truth": False,
            "road_edge_binding_is_resolved": False,
            "full_page_text_is_stored": False,
            "field_annotations_are_independent": False,
        },
        "limitations": [
            "All official notices are historical records.",
            "Road names and endpoints still require map binding before routing use.",
            "Image candidates and management or user reports in the local supporting dataset do not have a fully adjudicated event-edge truth set.",
            "The 35 Amap road records are a single historical snapshot, not continuous campus sensing.",
            "The six management or report replay cases are simulated inputs.",
        ],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a privacy-reduced official-notice development dataset.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace generated records and manifest after reviewing existing files.",
    )
    args = parser.parse_args()
    manifest = build_dataset(overwrite=args.overwrite)
    print(json.dumps({
        "record_count": manifest["record_count"],
        "manual_audit_label_count": manifest["manual_audit_label_count"],
        "source_group_count": len(manifest["source_groups"]),
        "records_sha256": manifest["records_sha256"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
