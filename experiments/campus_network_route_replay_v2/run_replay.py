"""Paired route replay on the checked-in campus graph with simulated events only."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial import routing, temporal_routing  # noqa: E402
from spatial.network import load_or_download_network  # noqa: E402


HERE = Path(__file__).resolve().parent
CASE_PATH = HERE / "cases.json"
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
ROWS_PATH = HERE / "paired_rows.csv"
SUMMARY_PATH = HERE / "summary.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _route(graph, case: dict[str, Any], conditions: list[dict] | None = None) -> dict:
    return routing.compute_route(
        graph,
        int(case["start_node"]),
        int(case["end_node"]),
        constraints={},
        weights=None,
        mode="walk",
        road_conditions=conditions or [],
        strategy_name="shortest",
    )


def _targeted_event(graph, case: dict[str, Any], base: dict, *, late: bool) -> tuple[dict, tuple[int, int, int]]:
    edges = [tuple(map(int, edge)) for edge in base["recommended_edges"]]
    if not edges:
        raise ValueError(f"{case['case_id']}: production route returned no edges")
    fraction = float(case["target_edge_fraction"])
    index = min(len(edges) - 1, max(0, int(len(edges) * fraction)))
    target = edges[index]
    elapsed = sum(
        routing._edge_duration_min(graph[u][v][key], "walk", None) * 60.0
        for u, v, key in edges[:index]
    )
    target_duration = routing._edge_duration_min(
        graph[target[0]][target[1]][target[2]], "walk", None,
    ) * 60.0
    departure = float(case["departure_epoch"])
    if late:
        start_time = departure + float(base["duration_min"]) * 60.0 + 300.0
        end_time = start_time + 600.0
    else:
        start_time = departure + elapsed + max(1.0, target_duration * 0.25)
        end_time = departure + elapsed + max(2.0, target_duration * 0.75) + 1.0
    u, v, key = target
    event = {
        "id": f"simulated-{case['case_id']}-{'late' if late else 'overlap'}",
        "type": "event",
        "name": "SIMULATED ONLY: controlled temporary closure",
        "action": "closure",
        "affected_modes": ["walk"],
        "direction": "both",
        "start_time": start_time,
        "end_time": end_time,
        "edge": {
            "u": u, "v": v, "key": key,
            "edges": [[u, v, key]],
            "road_name": str(graph[u][v][key].get("name") or "unnamed campus edge"),
        },
        "source": {"kind": "experiment_simulation", "truth_status": "constructed"},
    }
    return event, target


def _temporal_route(graph, case: dict, event: dict) -> tuple[dict, list[dict], dict]:
    return temporal_routing.compute_route_with_temporal_conditions(
        routing.compute_route,
        graph=graph,
        mode="walk",
        departure_epoch=float(case["departure_epoch"]),
        base_conditions=[],
        scheduled_conditions=[event],
        route_kwargs={
            "G": graph,
            "start_node": int(case["start_node"]),
            "end_node": int(case["end_node"]),
            "constraints": {},
            "weights": None,
            "mode": "walk",
            "strategy_name": "shortest",
        },
    )


def run(data: dict | None = None) -> tuple[list[dict], dict]:
    data = data or json.loads(CASE_PATH.read_text(encoding="utf-8"))
    graph = load_or_download_network()
    rows: list[dict] = []
    for case in data["cases"]:
        case = {**case, "departure_epoch": data["departure_epoch"],
                "target_edge_fraction": data["target_edge_fraction"]}
        base = _route(graph, case)
        target_event, target = _targeted_event(graph, case, base, late=False)
        timed, effective, solver = _temporal_route(graph, case, target_event)
        late_event, late_target = _targeted_event(graph, case, base, late=True)
        late, late_effective, late_solver = _temporal_route(graph, case, late_event)

        timed_edges = [tuple(map(int, edge)) for edge in timed["recommended_edges"]]
        late_edges = [tuple(map(int, edge)) for edge in late["recommended_edges"]]
        base_edges = [tuple(map(int, edge)) for edge in base["recommended_edges"]]
        if target not in base_edges:
            raise AssertionError(f"{case['case_id']}: synthetic target was not on the base route")
        if target in timed_edges:
            raise AssertionError(f"{case['case_id']}: route solver retained an overlapping closed edge")
        if late_target not in late_edges or late_edges != base_edges:
            raise AssertionError(f"{case['case_id']}: a future event affected a route before its window")

        for treatment, result, effective_conditions, solver_info, target_edge in (
            ("overlapping_synthetic_closure", timed, effective, solver, target),
            ("event_after_route_window", late, late_effective, late_solver, late_target),
        ):
            result_edges = [tuple(map(int, edge)) for edge in result["recommended_edges"]]
            rows.append({
                "case_id": case["case_id"],
                "treatment": treatment,
                "evidence_status": "simulated_event_on_local_campus_graph",
                "start_node": int(case["start_node"]),
                "end_node": int(case["end_node"]),
                "target_directed_edge": json.dumps(target_edge),
                "target_road_name": str(graph[target_edge[0]][target_edge[1]][target_edge[2]].get("name") or ""),
                "route_edges": json.dumps(result_edges),
                "base_route_edges": json.dumps(base_edges),
                "path_changed": result_edges != base_edges,
                "target_edge_avoided": target_edge not in result_edges,
                "base_distance_m": round(float(base["recommended_length_m"]), 3),
                "route_distance_m": round(float(result["recommended_length_m"]), 3),
                "base_duration_min": round(float(base["duration_min"]), 6),
                "route_duration_min": round(float(result["duration_min"]), 6),
                "effective_event_count": len(effective_conditions),
                "temporal_iterations": int(solver_info["iterations"]),
                "temporal_converged": bool(solver_info["converged"]),
                "event_start_epoch": float(target_event["start_time"] if treatment == "overlapping_synthetic_closure" else late_event["start_time"]),
                "event_end_epoch": float(target_event["end_time"] if treatment == "overlapping_synthetic_closure" else late_event["end_time"]),
            })

    summary = {
        "version": data["version"],
        "evidence_class": data["evidence_class"],
        "case_denominator": len(data["cases"]),
        "row_denominator": len(rows),
        "production_functions": [
            "spatial.routing.compute_route",
            "spatial.temporal_routing.compute_route_with_temporal_conditions",
        ],
        "graph": {
            "path": "data/whu_road_network.graphml",
            "sha256": _sha256(GRAPH_PATH),
            "nodes": int(graph.number_of_nodes()),
            "directed_edges": int(graph.number_of_edges()),
            "note": "local cached graph snapshot; network topology is real project data, event truth is simulated",
        },
        "input_fingerprints": {
            "cases": _sha256(CASE_PATH),
            "runner": _sha256(Path(__file__)),
            "routing": _sha256(ROOT / "spatial" / "routing.py"),
            "temporal_routing": _sha256(ROOT / "spatial" / "temporal_routing.py"),
        },
        "outcomes": {
            treatment: {
                "rows": sum(row["treatment"] == treatment for row in rows),
                "path_changed": sum(row["treatment"] == treatment and row["path_changed"] for row in rows),
                "target_edge_avoided": sum(row["treatment"] == treatment and row["target_edge_avoided"] for row in rows),
                "temporal_converged": sum(row["treatment"] == treatment and row["temporal_converged"] for row in rows),
            }
            for treatment in ("overlapping_synthetic_closure", "event_after_route_window")
        },
        "limitations": [
            "controlled events, their windows, and event truth are simulated; no official notice, supplier event, or field observation was used",
            "the local graph is not ground-truth verified for real-time passability",
            "this replay calls the production route and temporal solver, but not Flask endpoint authorization, navigation UI, GPS, or external providers",
            "only walk/shortest is evaluated; no broad performance or field-safety claim is supported",
        ],
    }
    return rows, summary


def write_outputs(rows: list[dict], summary: dict) -> None:
    fields = list(rows[0]) if rows else []
    with ROWS_PATH.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    replay_rows, replay_summary = run()
    write_outputs(replay_rows, replay_summary)
    print(json.dumps(replay_summary["outcomes"], ensure_ascii=False, indent=2))
