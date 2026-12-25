"""Audit how source review and road-event adoption affect a fixed route.

The audit reuses the production-backed replay builder's computation without
calling its artifact writer. All synthetic clue and condition stores are
isolated in a temporary directory by that builder.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUILDER_PATH = ROOT / "experiments" / "multisource_interactive_replay_v1" / "build_replay.py"
OUTPUT_PATH = HERE / "decision_audit.json"
VIEWER_SUMMARY_PATH = (
    ROOT / "experiments" / "multisource_interactive_replay_v1" / "verification_summary.json"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _edge_identity(edge: list[int] | tuple[int, ...]) -> tuple[int, int, int]:
    u, v, key = map(int, edge)
    return min(u, v), max(u, v), key


def _route_uses_target(route: dict, target_edges: list[list[int]]) -> bool:
    target = {_edge_identity(edge) for edge in target_edges}
    used = {_edge_identity(edge) for edge in route["edges"]}
    return bool(target & used)


def _load_builder():
    spec = importlib.util.spec_from_file_location("multisource_replay_builder", BUILDER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load replay builder: {BUILDER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build() -> dict:
    builder = _load_builder()
    # _make_replay computes production routes and uses TemporaryDirectory for
    # clue/event storage. Calling it directly avoids writing to the old viewer.
    data, checks = builder._make_replay()
    viewer_summary = json.loads(VIEWER_SUMMARY_PATH.read_text(encoding="utf-8"))
    routes = data["routes"]
    scenarios = data["scenarios"]
    target_edges = data["target"]["edge_ids"]
    baseline = routes["baseline"]["distance_m"]

    cases = [
        ("single_pending", "single", 1, "fallback", "not_applicable", 0,
         "One unverified notice creates conditional branches; it does not publish a road closure."),
        ("forwarded_duplicate", "forwarded", 2, "fallback", "known_same_source", 0,
         "The forwarded record is a second clue record but the same source lineage."),
        ("distinct_ids_unreviewed", "independent", 1, "fallback", "unknown", 0,
         "Different record IDs create two lineages, but do not prove independent collection."),
        ("independent_review_only", "independent", 2, "fallback", "independent_verified", 0,
         "Human source review verifies independence; a separate road-state adoption is still absent."),
        ("closure_adopted", "independent", 3, "closed", "independent_verified", 1,
         "A separate human road-state review adopts one closure event into the route snapshot."),
        ("expired_notice", "expired", 1, "expired", "not_applicable", 0,
         "The clue is expired at decision time and contributes no active road condition."),
    ]

    rows = []
    for case_id, scenario_name, step_index, route_key, relation, active_conditions, meaning in cases:
        step = scenarios[scenario_name]["steps"][step_index]
        route = routes[route_key]
        if step["active_route"] != route_key:
            raise AssertionError(f"Scenario route mismatch for {case_id}")
        row = {
            "case": case_id,
            "scenario_step": step["title"],
            "source_relation": relation,
            "clue_records": int(step["source_count"]),
            "source_lineages": int(step["lineage_count"]),
            "independence_verified_clues": int(step["independent_count"]),
            "effective_road_condition_count": active_conditions,
            "target_state": step["target_state"],
            "route_basis": route_key,
            "distance_m": route["distance_m"],
            "delta_from_baseline_m": round(route["distance_m"] - baseline, 1),
            "uses_target_edge": _route_uses_target(route, target_edges),
            "meaning": meaning,
        }
        rows.append(row)

    by_case = {row["case"]: row for row in rows}
    expiry_check = next(
        item for item in checks["checks"] if item["name"] == "过期事件不改变路线"
    )
    assertions = {
        "forwarded_notice_does_not_add_lineage": (
            by_case["forwarded_duplicate"]["clue_records"] == 2
            and by_case["forwarded_duplicate"]["source_lineages"] == 1
        ),
        "different_ids_do_not_prove_independence": (
            by_case["distinct_ids_unreviewed"]["source_lineages"] == 2
            and by_case["distinct_ids_unreviewed"]["independence_verified_clues"] == 0
            and data["relation_statuses"]["distinct_before_review"] == "unknown"
        ),
        "audited_source_relation_is_independent": (
            data["relation_statuses"]["independent_after_review"] == "independent_verified"
            and data["relation_statuses"]["same_source"] == "known_same_source"
        ),
        "source_review_alone_does_not_publish_closure": (
            by_case["independent_review_only"]["effective_road_condition_count"] == 0
            and by_case["independent_review_only"]["route_basis"] == "fallback"
        ),
        "adopted_closure_avoids_target_edge": (
            by_case["closure_adopted"]["effective_road_condition_count"] == 1
            and not by_case["closure_adopted"]["uses_target_edge"]
        ),
        "fallback_and_adopted_closure_route_are_equal_in_this_case": (
            routes["fallback"]["edges"] == routes["closed"]["edges"]
        ),
        "expired_event_restores_baseline": (
            routes["expired"]["edges"] == routes["baseline"]["edges"]
            and by_case["expired_notice"]["effective_road_condition_count"] == 0
            and expiry_check["passed"]
            and "有效事件数=0" in expiry_check["detail"]
        ),
    }
    if not all(assertions.values()):
        raise AssertionError(f"Decision audit assertions failed: {assertions}")

    viewer_route = viewer_summary["route"]
    viewer_matches = (
        viewer_summary["graph_sha256"] == data["graph"]["sha256"]
        and viewer_route["baseline_distance_m"] == routes["baseline"]["distance_m"]
        and viewer_route["fallback_distance_m"] == routes["fallback"]["distance_m"]
        and viewer_route["confirmed_closed_distance_m"] == routes["closed"]["distance_m"]
        and viewer_route["expired_distance_m"] == routes["expired"]["distance_m"]
    )
    if not viewer_matches:
        raise AssertionError("Independent audit and interactive viewer results do not match")

    graph_path = ROOT / data["graph"]["path"]
    result = {
        "version": "multisource-decision-audit-v1",
        "evidence": "constructed messages and reviews; production project algorithms; local graph snapshot",
        "route": data["route"],
        "graph": data["graph"],
        "target_road": data["target"]["road_name"],
        "target_edge_count": len(target_edges),
        "routes": {
            key: {"distance_m": value["distance_m"], "uses_target_edge": _route_uses_target(value, target_edges)}
            for key, value in routes.items()
        },
        "cases": rows,
        "assertions": assertions,
        "viewer_crosscheck": {
            "matched_graph_and_route_distances": viewer_matches,
            "viewer_summary_path": str(VIEWER_SUMMARY_PATH.relative_to(ROOT)),
        },
        "checks_from_production_replay": checks["checks"],
        "input_fingerprints": {
            "replay_builder": _sha256(BUILDER_PATH),
            "graph": _sha256(graph_path),
            "source_audit": _sha256(ROOT / "spatial" / "road_clues.py"),
            "route_algorithm": _sha256(ROOT / "spatial" / "routing.py"),
            "conditional_planner": _sha256(ROOT / "agents" / "scene_execution.py"),
            "event_store": _sha256(ROOT / "spatial" / "road_conditions.py"),
            "temporal_solver": _sha256(ROOT / "spatial" / "temporal_routing.py"),
        },
        "limitations": [
            "notice, report, source relationship and closure truth are simulated inputs",
            "the algorithm outputs use the current project implementation, not a provider or campus live feed",
            "a source-independence review and a road-state closure adoption are separate human-reviewed operations",
            "equal fallback and closure paths in this fixed case do not establish a quality advantage for fusion",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
