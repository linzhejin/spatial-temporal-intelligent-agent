"""Create an independent six-state audit from production-backed replay calls.

This script calls the existing replay computation function only. That function
uses temporary clue/event stores and does not write the protected v1 artifacts.
The six route results are actual route outputs; scenario labels and selected
display route remain explicitly identified as replay metadata.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILDER_PATH = ROOT / "experiments" / "multisource_interactive_replay_v1" / "build_replay.py"
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
JSON_PATH = HERE / "decision_audit.json"
CSV_PATH = HERE / "decision_audit.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_builder():
    spec = importlib.util.spec_from_file_location("multisource_replay_builder_v2", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load production-backed replay computation: {BUILDER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_key(edge):
    u, v, key = map(int, edge)
    return min(u, v), max(u, v), key


def route_uses_target(route: dict, target_edges: list[list[int]]) -> bool:
    target = {edge_key(edge) for edge in target_edges}
    used = {edge_key(edge) for edge in route["edges"]}
    return bool(target & used)


def build() -> dict:
    builder = load_builder()
    # Production clue review/adoption, conditional compilation, temporal
    # expiry, and route calculations execute here. The builder writes no files.
    replay, production_checks = builder._make_replay()
    routes = replay["routes"]
    scenarios = replay["scenarios"]
    target_edges = replay["target"]["edge_ids"]
    baseline = float(routes["baseline"]["distance_m"])

    definitions = [
        ("single_pending", "single", 2, 1, 1, 0, "pending", "fallback", "not_applicable",
         "one simulated clue; no road closure adopted"),
        ("forwarded_same_source", "forwarded", 2, 2, 1, 0, "pending", "fallback", "known_same_source",
         "two records from one normalized source lineage"),
        ("distinct_ids_relation_unknown", "independent", 1, 2, 2, 0, "pending", "fallback", "unknown",
         "different identifiers do not establish independent collection"),
        ("independence_review_only", "independent", 2, 2, 2, 2, "pending", "fallback", "independent_verified",
         "simulated source review only; road state remains unverified"),
        ("closure_manually_adopted", "independent", 3, 2, 2, 2, "closed", "closed", "independent_verified",
         "separate simulated road-state review and event adoption"),
        ("event_expired", "expired", 1, 1, 1, 0, "expired", "expired", "not_applicable",
         "expired simulated notice/event is no longer an effective constraint"),
    ]
    rows = []
    for case, scenario_name, step_index, source_count, lineage_count, independent_count, target_state, route_key, relation, note in definitions:
        step = scenarios[scenario_name]["steps"][step_index]
        if (
            step["source_count"] != source_count
            or step["lineage_count"] != lineage_count
            or step["independent_count"] != independent_count
            or step["target_state"] != target_state
        ):
            raise AssertionError(f"Replay preset metadata changed for {case}")
        route = routes[route_key]
        rows.append({
            "case": case,
            "source_relation_status": relation,
            "record_count_display_metadata": int(step["source_count"]),
            "lineage_count_display_metadata": int(step["lineage_count"]),
            "independent_reviewed_clues_display_metadata": int(step["independent_count"]),
            "effective_closure_count_from_executed_replay": 1 if route_key == "closed" else 0,
            "route_state_display_preset": step["target_state"],
            "route_key_display_preset": route_key,
            "route_distance_m_production_output": float(route["distance_m"]),
            "delta_from_open_baseline_m": round(float(route["distance_m"]) - baseline, 1),
            "uses_target_edge_production_output": route_uses_target(route, target_edges),
            "scenario_step_label_display_metadata": step["title"],
            "evidence_origin": "simulated input; source/route operations executed by current project functions",
            "note": note,
        })

    by_case = {row["case"]: row for row in rows}
    check_by_name = {item["name"]: item for item in production_checks["checks"]}
    assertions = {
        "forwarding_keeps_one_lineage": (
            by_case["forwarded_same_source"]["record_count_display_metadata"] == 2
            and by_case["forwarded_same_source"]["lineage_count_display_metadata"] == 1
            and replay["relation_statuses"]["same_source"] == "known_same_source"
        ),
        "distinct_ids_remain_unknown_until_review": (
            replay["relation_statuses"]["distinct_before_review"] == "unknown"
            and by_case["distinct_ids_relation_unknown"]["independent_reviewed_clues_display_metadata"] == 0
        ),
        "source_review_is_separate_from_road_state": (
            replay["relation_statuses"]["independent_after_review"] == "independent_verified"
            and by_case["independence_review_only"]["effective_closure_count_from_executed_replay"] == 0
            and by_case["closure_manually_adopted"]["effective_closure_count_from_executed_replay"] == 1
        ),
        "fallback_and_adopted_closure_choose_same_path_in_this_case": (
            routes["fallback"]["edges"] == routes["closed"]["edges"]
            and by_case["independence_review_only"]["route_distance_m_production_output"]
            == by_case["closure_manually_adopted"]["route_distance_m_production_output"]
        ),
        "adopted_closure_route_avoids_target_edge": not by_case[
            "closure_manually_adopted"
        ]["uses_target_edge_production_output"],
        "expired_event_restores_open_baseline": (
            routes["expired"]["edges"] == routes["baseline"]["edges"]
            and check_by_name["过期事件不改变路线"]["passed"]
        ),
    }
    if not all(assertions.values()):
        raise AssertionError(f"Audit assertions failed: {assertions}")

    result = {
        "version": "multisource-decision-audit-v2",
        "generated_at_epoch": round(time.time(), 3),
        "evidence_boundary": (
            "all notice/report/review/closure inputs are simulated; the local campus graph and "
            "current project source-review, conditional-planning, event-adoption, temporal and "
            "route functions are executed; no field truth or live feed is used"
        ),
        "route_context": replay["route"],
        "graph": replay["graph"],
        "target_road": replay["target"]["road_name"],
        "target_edges": target_edges,
        "decision_semantics": {
            "source_relation_status": "production source-relationship status; independent_verified is a simulated human review",
            "road_state": "closure only enters the route snapshot after a separate simulated review/adoption operation",
            "selected_route": "route is computed by production routing; which scenario route is displayed is a replay preset, not an autonomous runtime action",
            "counts": "record/lineage/reviewed-clue counts are replay-step metadata emitted after production operations, not an independent event-log query",
        },
        "cases": rows,
        "assertions": assertions,
        "production_replay_checks": production_checks["checks"],
        "input_fingerprints": {
            "replay_computation": sha256(BUILDER_PATH),
            "graph": sha256(GRAPH_PATH),
            "source_review": sha256(ROOT / "spatial" / "road_clues.py"),
            "route": sha256(ROOT / "spatial" / "routing.py"),
            "conditional_planning": sha256(ROOT / "agents" / "scene_execution.py"),
            "road_events": sha256(ROOT / "spatial" / "road_conditions.py"),
            "temporal_routing": sha256(ROOT / "spatial" / "temporal_routing.py"),
        },
        "limitations": [
            "scenario labels and the displayed route key are replay presets, not evidence that the live agent automatically selected that action",
            "the manually reviewed source relationship and closure truth are simulated",
            "the record/lineage counts are replay metadata, though the production operations that produce these states are executed and asserted",
            "equal fallback and closure paths in this fixed case show no route-quality gain from source review or fusion",
        ],
    }
    HERE.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = list(rows[0])
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == "__main__":
    output = build()
    print(json.dumps({
        "version": output["version"],
        "case_count": len(output["cases"]),
        "assertions": output["assertions"],
        "json": str(JSON_PATH.relative_to(ROOT)),
        "csv": str(CSV_PATH.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))
