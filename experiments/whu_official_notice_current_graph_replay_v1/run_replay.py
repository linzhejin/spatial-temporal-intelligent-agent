"""Replay an official WHU notice against one manually selected current-graph edge.

Historical observation times are simulated. The current graph is not a historic
snapshot. The selected edge is a candidate only, not a verified match for the
full notice segment.
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import scene_execution, tools  # noqa: E402
from spatial import road_clues  # noqa: E402
from spatial.coord_transform import wgs84_to_gcj02  # noqa: E402
from spatial.network import load_or_download_network  # noqa: E402
from spatial.road_conditions import _edge_line, snap_to_edge  # noqa: E402
from spatial.routing_index import get_routing_index  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE_PATH = HERE / "source_record.json"
GRAPH_PATH = ROOT / "data" / "whu_road_network.graphml"
ROWS_PATH = HERE / "route_rows.csv"
SUMMARY_PATH = HERE / "summary.json"
SOURCE_URL = "https://www.whu.edu.cn/info/5231/280604.htm"
MANUAL_EDGE = (1379619930, 12805877877, 0)
START_NODE = 1379619930
END_NODE = 13550822534


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iso_epoch(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


def _candidate_snap(graph):
    u, v, key = MANUAL_EDGE
    edge_data = graph.get_edge_data(u, v, key)
    if not edge_data or "松园中路" not in str(edge_data.get("name") or ""):
        raise AssertionError("the selected current-graph edge is no longer named 松园中路")
    point = _edge_line(graph, u, v, edge_data).interpolate(0.5, normalized=True)
    lng_gcj, lat_gcj = wgs84_to_gcj02(float(point.x), float(point.y))
    snap = snap_to_edge(graph, lng_gcj, lat_gcj, edge_ref=MANUAL_EDGE)
    if not snap or (int(snap["u"]), int(snap["v"]), int(snap["key"])) != MANUAL_EDGE:
        raise AssertionError("production map snap did not preserve the manual candidate edge")
    return lng_gcj, lat_gcj, snap


def _run_case(graph, source, window, actual_now_epoch):
    observation_text = window["start"][:10] + "T08:30:00+08:00"
    observation_epoch = _iso_epoch(observation_text)
    draft = {
        "event_type": "event",
        "road_hint": source["road_name"],
        "action": "closure",
        "direction": "both",
        "affected_modes": ["drive"],
        "blocked_modes": ["drive"],
        "valid_from": window["start"],
        "valid_to": window["end"],
        "evidence": [
            "Official notice restricts non-exam motor vehicles on the named segment.",
            "The exact directed-edge range and direction are not verified.",
        ],
    }
    source_record = road_clues.registry["official_notice"].fetch(
        text=source["source_summary"],
        summary="武大保卫部：松园中路考试期间临时机动车管控",
        draft=draft,
        confidence=0.3,
        source_url=SOURCE_URL,
        reported_at=None,
    )[0]
    lng_gcj, lat_gcj, snap = _candidate_snap(graph)
    with tempfile.TemporaryDirectory(prefix="whu_notice_replay_") as temp_dir:
        store_path = Path(temp_dir) / "pending_clues.json"
        original_store = road_clues._CLUES_FILE
        try:
            road_clues._CLUES_FILE = str(store_path)
            with patch.object(road_clues.time, "time", return_value=observation_epoch):
                clue = road_clues.create_clue(source_record, actor="controlled replay input")
                bound = road_clues.add_candidate(
                    clue["clue_id"], lng_gcj, lat_gcj, snap,
                    actor="manual current-graph candidate selection",
                )
                reread = road_clues.get_clue(clue["clue_id"])
                if reread is None or reread["status"] not in {"pending", "reviewing"}:
                    raise AssertionError("temporary source clue did not remain pending")
                if bound["condition_ids"]:
                    raise AssertionError("pending clue must not publish a road condition")

                mode_graph = get_routing_index(graph).for_mode("drive").graph
                compiled = scene_execution.build_pending_clue_scenarios(
                    {"mode": "drive", "strategy": "shortest"},
                    [reread],
                    route_graph=mode_graph,
                    mode="drive",
                    now_epoch=observation_epoch,
                )

                start = graph.nodes[START_NODE]
                end = graph.nodes[END_NODE]
                actual_now = actual_now_epoch
                route_rows = []
                routes = {}
                for scenario in compiled["decision_scenarios"]:
                    label = scenario["label"]
                    args = {
                        "start": {
                            "type": "coord", "name": "受控回放起点",
                            "coordinates": {"lng": float(start["x"]), "lat": float(start["y"])},
                        },
                        "end": {
                            "type": "coord", "name": "受控回放终点",
                            "coordinates": {"lng": float(end["x"]), "lat": float(end["y"])},
                        },
                        "mode": "drive",
                        "strategy": "shortest",
                        "constraints": scenario["overrides"].get("constraints") or {},
                    }
                    context = {
                        "query": "official notice controlled replay",
                        "_route_graph_snapshot": graph,
                        "_route_conditions_snapshot": [],
                        "_route_event_history_snapshot": [],
                        "_route_weather_snapshot": {"live": None},
                        "_route_live_traffic_loaded": True,
                        "_route_live_traffic_checked_at": actual_now,
                        "_route_plan_now_epoch": observation_epoch,
                    }
                    result, artifact = tools.execute_tool("plan_route", args, context)
                    route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
                    if not isinstance(route, dict):
                        raise AssertionError(
                            f"production plan_route failed for {label}: "
                            f"{(result or {}).get('error') or (result or {}).get('message')}"
                        )
                    edge_ids = route.get("recommended_edge_ids") or route.get("recommended_edges") or []
                    edge_tuples = [tuple(map(int, item)) for item in edge_ids]
                    candidate_ids = {
                        tuple(map(int, edge_id)) for edge_id in compiled["candidate_edge_ids"]
                    }
                    routes[label] = route
                    route_rows.append({
                        "window_start": window["start"],
                        "window_end": window["end"],
                        "simulated_observation_time": observation_text,
                        "clue_id": reread["clue_id"],
                        "source_lineage_id": reread.get("source_lineage_id"),
                        "source_independence_status": reread.get("source_independence_status"),
                        "branch": label,
                        "branch_feedback_is_simulated_hypothesis": True,
                        "field_confirmation_received": False,
                        "recommended_edges": json.dumps(edge_tuples),
                        "recommended_length_m": round(float(route.get("recommended_length_m", 0)), 3),
                        "duration_min_estimate": round(float(route.get("duration_min", 0)), 6),
                        "manual_candidate_edge_on_route": any(edge in candidate_ids for edge in edge_tuples),
                        "route_status": result.get("decision_status") if isinstance(result, dict) else None,
                        "condition_published": False,
                    })

                assessment = scene_execution.assess_pending_clue_route_window(
                    compiled,
                    routes["现场确认可以通行"],
                    route_graph=mode_graph,
                    mode="drive",
                    departure_epoch=observation_epoch,
                    road_conditions=[],
                    weather_info=None,
                )
        finally:
            road_clues._CLUES_FILE = original_store

    return route_rows, {
        "window": {"start": window["start"], "end": window["end"]},
        "simulated_observation_time": observation_text,
        "clue_status": "reviewing",
        "condition_published": False,
        "source_lineage_id": reread.get("source_lineage_id"),
        "source_independence_status": reread.get("source_independence_status"),
        "manual_candidate": {
            "selected_directed_edge": list(MANUAL_EDGE),
            "road_name": snap["road_name"],
            "snap_distance_m": snap["dist_m"],
            "bound_edge_count": len(snap["edges"]),
            "bound_edges": snap["edges"],
            "notice_endpoint_match": False,
            "whole_notice_segment_bound": False,
        },
        "time_window_assessment": assessment,
        "routes": {
            row["branch"]: {
                "branch_feedback_is_simulated_hypothesis": True,
                "field_confirmation_received": False,
                "length_m": row["recommended_length_m"],
                "duration_min_estimate": row["duration_min_estimate"],
                "candidate_edge_on_route": row["manual_candidate_edge_on_route"],
                "edges": json.loads(row["recommended_edges"]),
            }
            for row in route_rows
        },
    }


def run():
    source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    graph = load_or_download_network()
    actual_now_epoch = time.time()
    rows = []
    cases = []
    for window in source["valid_windows_local"]:
        case_rows, case_summary = _run_case(graph, source, window, actual_now_epoch)
        rows.extend(case_rows)
        cases.append(case_summary)

    summary = {
        "experiment_id": "whu-official-notice-current-graph-replay-v1",
        "evidence_class": "one real official historical notice + current local graph + manual unverified candidate + simulated observation times",
        "source_url": SOURCE_URL,
        "source_count": 1,
        "verified_independent_source_pairs": 0,
        "source_independence_status": "single source; independence is not assessable",
        "field_truth": False,
        "historical_graph_snapshot": False,
        "production_functions_exercised": [
            "spatial.road_clues.registry['official_notice'].fetch",
            "spatial.road_clues.create_clue",
            "spatial.road_clues.add_candidate",
            "spatial.road_conditions.snap_to_edge",
            "agents.scene_execution.build_pending_clue_scenarios",
            "agents.scene_execution.assess_pending_clue_route_window",
            "agents.tools.execute_tool('plan_route')",
        ],
        "graph": {
            "path": "data/whu_road_network.graphml",
            "sha256": _sha256(GRAPH_PATH),
            "nodes": graph.number_of_nodes(),
            "directed_edges": graph.number_of_edges(),
        },
        "input_fingerprints": {
            "source_record": _sha256(SOURCE_PATH),
            "runner": _sha256(Path(__file__)),
            "road_clues": _sha256(ROOT / "spatial" / "road_clues.py"),
            "road_conditions": _sha256(ROOT / "spatial" / "road_conditions.py"),
            "scene_execution": _sha256(ROOT / "agents" / "scene_execution.py"),
            "direct_route_handler": _sha256(ROOT / "agents" / "direct_route_handler.py"),
            "routing": _sha256(ROOT / "spatial" / "routing.py"),
        },
        "cases": cases,
        "denominator": {"source_windows": len(cases), "routes": len(rows)},
        "limitations": [
            "the notice endpoint names were not matched to exact graph nodes or the full segment; the selected single edge is a manual candidate only",
            "the source names non-exam motor vehicles; product drive mode cannot represent the exam-duty vehicle exception",
            "the source does not state pedestrian or bicycle closure, so this replay does not infer either openness or closure for those modes",
            "both direction is a human scenario assumption; the source does not state edge direction",
            "each 07:00-18:00 daily window is a separate temporary clue; this is not an automatic recurring-schedule parser",
            "observation times are simulated and the graph is a current local cache, not the historical 2026-12-19/20 road graph",
            "one official issuer is used; no independent second source, field truth, supplier road event, or real user navigation was used",
            "the experiment creates a temporary pending clue and executes route branches; it does not adopt an event or test the signed conditional navigation token/UI flow",
            "ETA is an uncalibrated estimate; overlap preserves all branches and does not establish current passability",
        ],
    }
    return rows, summary


def write_outputs(rows, summary):
    with ROWS_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    result_rows, result_summary = run()
    write_outputs(result_rows, result_summary)
    print(json.dumps({
        "denominator": result_summary["denominator"],
        "cases": [{
            "window": case["window"],
            "time_window_assessment": case["time_window_assessment"]["status"],
            "routes_m": {label: route["length_m"] for label, route in case["routes"].items()},
        } for case in result_summary["cases"]],
    }, ensure_ascii=False, indent=2))
