"""Reproducible campus-graph development replay of simulated road closures.

Roads and OD anchors come from local frozen inputs; closures, departure times,
and affected modes are fabricated. Selecting the positive closure on the
baseline route deliberately makes that baseline violate the constructed rule.
This is a functional stress test, not a real-world accuracy benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial.routing import RouteNoPathError, compute_route  # noqa: E402
from spatial.temporal_routing import compute_route_with_temporal_conditions  # noqa: E402

GRAPH_PATH = ROOT / "data/whu_road_network.graphml"
ANCHOR_PATH = ROOT / "experiments/datasets/controlled_spatial_v1/walk_anchors.json"
DEPARTURE = 1_800_000_000.0
SEED = 20261220
PAIR_COUNT = 12
SCENARIOS = ("active_walk", "other_mode", "expired", "future")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_pairs(anchors: list[dict], *, seed: int = SEED, count: int = PAIR_COUNT):
    """Select without replacement from POI anchors before running any route."""
    available = sorted((item["poi_id"], int(item["node_id"])) for item in anchors
                       if str(item.get("poi_id", "")).startswith("poi_")
                       and item.get("node_id") is not None)
    if len({item[0] for item in available}) != len(available):
        raise ValueError("duplicate POI identifiers")
    if count < 1 or len(available) < count * 2:
        raise ValueError("insufficient anchors")
    chosen = random.Random(seed).sample(available, count * 2)
    return [(chosen[2 * i], chosen[2 * i + 1]) for i in range(count)]


def simulated_event(edge: tuple[int, int, int], scenario: str) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    u, v, key = map(int, edge)
    start, end = DEPARTURE - 3600, DEPARTURE + 86400
    if scenario == "expired":
        start, end = DEPARTURE - 7200, DEPARTURE - 3600
    elif scenario == "future":
        start, end = DEPARTURE + 86400, DEPARTURE + 90000
    return {
        "id": f"simulated-{scenario}", "type": "event", "name": "模拟封闭",
        "source": {"kind": "simulated_evaluation"}, "action": "closure",
        "affected_modes": ["drive"] if scenario == "other_mode" else ["walk"],
        "direction": "both", "start_time": start, "end_time": end,
        "edge": {"u": u, "v": v, "key": key, "edges": [[u, v, key]]},
    }


def check_path(graph, edges, start, end, prohibited):
    """Independent edge/endpoint inspection; no product event resolver is used."""
    valid = True
    previous = start
    length = 0.0
    illegal = []
    for item in edges:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            valid = False
            break
        u, v, key = item
        if u != previous or not graph.has_edge(u, v, key):
            valid = False
            break
        if (u, v, key) in prohibited:
            illegal.append([u, v, key])
        length += float(graph[u][v][key]["length"])
        previous = v
    if previous != end:
        valid = False
    return {"valid_chain": valid, "known_prohibited_edges": illegal,
            "length_m": round(length, 3) if valid else None}


def run_case(graph, start, end, edge, scenario):
    event = simulated_event(edge, scenario)
    prohibited = {edge, (edge[1], edge[0], edge[2])} if scenario == "active_walk" else set()
    started = time.perf_counter()
    try:
        result, effective, policy = compute_route_with_temporal_conditions(
            compute_route, graph=graph, mode="walk", departure_epoch=DEPARTURE,
            base_conditions=[], scheduled_conditions=[event],
            route_kwargs={"G": graph, "start_node": start, "end_node": end,
                          "mode": "walk", "strategy_name": "shortest"},
        )
    except RouteNoPathError:
        return {"outcome": "no_path", "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "independently_proved_no_path": False}
    except Exception as error:
        return {"outcome": "error", "error_type": type(error).__name__,
                "message": str(error)[:200], "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}
    edges = [list(item) for item in result["shortest_edges"]]
    return {"outcome": "route", "edges": edges,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "iterations": policy["iterations"], "effective_condition_count": len(effective),
            "inspection": check_path(graph, edges, start, end, prohibited)}


def run_replay(graph, anchors, *, pair_count=PAIR_COUNT, seed=SEED):
    cases = []
    for index, (origin, destination) in enumerate(selected_pairs(anchors, seed=seed, count=pair_count), 1):
        start, end = origin[1], destination[1]
        row = {"case_id": f"sim_{index:03}", "origin": list(origin), "destination": list(destination)}
        try:
            started = time.perf_counter()
            baseline = compute_route(graph, start, end, mode="walk", strategy_name="shortest", road_conditions=[])
            edges = [tuple(item) for item in baseline["shortest_edges"]]
            if not edges:
                raise ValueError("baseline route has no edges")
            elapsed = round((time.perf_counter() - started) * 1000, 3)
        except Exception as error:
            row["baseline"] = {"outcome": "error", "error_type": type(error).__name__, "message": str(error)[:200]}
            row["scenarios"] = {}
            cases.append(row)
            continue
        edge = edges[len(edges) // 2]
        prohibited = {edge, (edge[1], edge[0], edge[2])}
        row["simulated_closure_edge"] = list(edge)
        row["baseline"] = {"outcome": "route", "edges": [list(item) for item in edges],
                           "elapsed_ms": elapsed, "inspection": check_path(graph, edges, start, end, prohibited)}
        row["scenarios"] = {}
        for scenario in SCENARIOS:
            result = run_case(graph, start, end, edge, scenario)
            if result["outcome"] == "route":
                result["same_edges_as_baseline"] = result["edges"] == row["baseline"]["edges"]
            row["scenarios"][scenario] = result
        cases.append(row)
    counts = {}
    for scenario in SCENARIOS:
        observations = [case["scenarios"][scenario] for case in cases if scenario in case["scenarios"]]
        outcomes = Counter(item["outcome"] for item in observations)
        routes = [item for item in observations if item["outcome"] == "route"]
        counts[scenario] = {"cases": len(observations), "outcomes": dict(outcomes),
                            "valid_chain": sum(bool(item["inspection"]["valid_chain"]) for item in routes),
                            "known_prohibited_edge_used": sum(bool(item["inspection"]["known_prohibited_edges"]) for item in routes),
                            "same_edges_as_baseline": sum(item["same_edges_as_baseline"] for item in routes)}
    return {"seed": seed, "requested_od_pairs": pair_count, "departure_epoch": DEPARTURE,
            "baseline_failures": sum(row["baseline"]["outcome"] != "route" for row in cases),
            "summary": counts, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file; existing files are never overwritten")
    args = parser.parse_args()
    inputs = {"graph_sha256": sha256(GRAPH_PATH), "anchors_sha256": sha256(ANCHOR_PATH),
              "replay_script_sha256": sha256(Path(__file__)),
              "routing_sha256": sha256(ROOT / "spatial/routing.py"),
              "conditions_sha256": sha256(ROOT / "spatial/road_conditions.py"),
              "temporal_sha256": sha256(ROOT / "spatial/temporal_routing.py")}
    graph = nx.read_graphml(GRAPH_PATH, node_type=int, force_multigraph=True)
    anchors = json.loads(ANCHOR_PATH.read_text(encoding="utf-8"))["anchors"]
    output = {"scope": "synthetic_scenarios_on_campus_graph_not_field_truth",
              "design": "positive closures deliberately target a baseline route edge; negative cases use other mode or inactive windows",
              "limitations": ["closure corridor beyond the named edge is not independently annotated",
                              "no-path outcomes are not independently proved",
                              "elapsed times are single local measurements, not performance claims",
                              "no evidence about source extraction, real closures or recognition accuracy"],
              "inputs": inputs, "python": sys.version.split()[0], "networkx": nx.__version__,
              **run_replay(graph, anchors)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "baseline_failures": output["baseline_failures"],
                      "summary": output["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
