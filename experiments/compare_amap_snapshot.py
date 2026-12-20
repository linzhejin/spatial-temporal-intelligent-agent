"""Compare a historic and current traffic matcher on one supplied snapshot.

The provider snapshot is obtained separately and is never published by this
tool. This is an observational diagnostic, not independent direction truth.
The baseline must be a trusted local commit because its Python code is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial import live_traffic, network  # noqa: E402
from spatial.routing import (  # noqa: E402
    RouteNoPathError,
    _edge_duration_min,
    compute_route,
)
from spatial.road_conditions import apply_conditions_to_graph  # noqa: E402
from spatial.routing_index import get_routing_index  # noqa: E402
from experiments.scene_constraint_replay import ANCHOR_PATH, selected_pairs  # noqa: E402

BASELINE = "cb9724106999a4b4dc61cd7655cabacb4378042c"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def summary(result):
    return {key: result[key] for key in (
        "matched_road_count", "matched_edge_count", "unmatched_road_count", "conditions_count",
    )}


def penalized_edges(result):
    return {tuple(edge) for condition in result["conditions"]
            for edge in condition["edge"]["directed_edges"]}


def exact_route_duration_s(graph, route_edges, penalty_map):
    """Recompute unrounded modelled duration from the same edge-level ETA rule."""
    total_s = 0.0
    for u, v, key in route_edges:
        attrs = graph[u][v][key]
        total_s += _edge_duration_min(
            attrs, "drive", penalty_map.get((u, v, key)),
        ) * 60.0
    return total_s


def route_effect_summary(drive_graph, conditions):
    """Replay fixed campus POI anchors with and without this snapshot's costs."""
    anchors = json.loads(ANCHOR_PATH.read_text(encoding="utf-8"))["anchors"]
    components = list(nx.weakly_connected_components(drive_graph))
    largest_component = max(components, key=len) if components else set()
    eligible = [item for item in anchors
                if item.get("node_id") is not None
                and int(item["node_id"]) in largest_component]
    pairs = selected_pairs(eligible, seed=20261220, count=12)
    traffic_edges = penalized_edges({"conditions": conditions})
    _, traffic_penalty_map, _, _ = apply_conditions_to_graph(
        drive_graph, conditions, "drive", strict=True,
    )
    evaluated = no_path = exposed = changed = 0
    for origin, destination in pairs:
        start, end = int(origin[1]), int(destination[1])
        kwargs = {
            "G": drive_graph, "start_node": start, "end_node": end,
            "mode": "drive", "strategy_name": "recommended",
            "weights": {"distance": 1, "slope": 0, "scenery": 0},
            "use_pareto_decision": False,
        }
        try:
            baseline = compute_route(**kwargs, road_conditions=[])
            traffic_aware = compute_route(**kwargs, road_conditions=conditions)
        except RouteNoPathError:
            no_path += 1
            continue
        baseline_edges = {tuple(edge) for edge in baseline["recommended_edges"]}
        traffic_edges_selected = {tuple(edge) for edge in traffic_aware["recommended_edges"]}
        evaluated += 1
        exposed += bool(baseline_edges & traffic_edges)
        changed += baseline_edges != traffic_edges_selected

    targeted_tested = targeted_no_path = targeted_changed = 0
    baseline_kept_penalty = traffic_kept_penalty = 0
    duration_deltas = []
    for edge in sorted(traffic_edges):
        u, v, key = edge
        if not drive_graph.has_edge(u, v, key):
            continue
        kwargs = {
            "G": drive_graph, "start_node": u, "end_node": v,
            "mode": "drive", "strategy_name": "recommended",
            "weights": {"distance": 1, "slope": 0, "scenery": 0},
            "use_pareto_decision": False,
        }
        try:
            baseline = compute_route(**kwargs, road_conditions=[])
            traffic_aware = compute_route(**kwargs, road_conditions=conditions)
        except RouteNoPathError:
            targeted_no_path += 1
            continue
        baseline_edges = {tuple(item) for item in baseline["recommended_edges"]}
        traffic_selected = {tuple(item) for item in traffic_aware["recommended_edges"]}
        targeted_tested += 1
        baseline_kept_penalty += edge in baseline_edges
        traffic_kept_penalty += edge in traffic_selected
        targeted_changed += baseline_edges != traffic_selected
        duration_delta = exact_route_duration_s(
            drive_graph, traffic_aware["recommended_edges"], traffic_penalty_map,
        ) - exact_route_duration_s(
            drive_graph, baseline["recommended_edges"], {},
        )
        if math.isfinite(duration_delta):
            duration_deltas.append(duration_delta)
    ordered_deltas = sorted(duration_deltas)
    median_duration_delta_s = None
    if ordered_deltas:
        middle = len(ordered_deltas) // 2
        median_duration_delta_s = round(
            ordered_deltas[middle] if len(ordered_deltas) % 2 else
            (ordered_deltas[middle - 1] + ordered_deltas[middle]) / 2, 4,
        )
    return {
        "anchor_source": "controlled_spatial_v1 campus POIs",
        "seed": 20261220,
        "requested_pairs": len(pairs),
        "evaluated_pairs": evaluated,
        "no_path_pairs": no_path,
        "baseline_routes_touching_penalized_edges": exposed,
        "routes_changed_after_traffic_costs": changed,
        "scope": "local campus-graph replay; anchor pairs are not surveyed driving trips",
        "edge_stress_replay": {
            "penalized_directed_edges_tested": targeted_tested,
            "no_path_edges": targeted_no_path,
            "baseline_recommendation_used_edge": baseline_kept_penalty,
            "traffic_aware_recommendation_kept_edge": traffic_kept_penalty,
            "recommendation_changed": targeted_changed,
            "median_modelled_duration_delta_s": (
                round(median_duration_delta_s, 3)
                if median_duration_delta_s is not None else None
            ),
            "scope": "each tested OD is the endpoints of a matched provider-penalized edge",
        },
    }


def compare(snapshot):
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE}:spatial/live_traffic.py"], cwd=ROOT,
    )
    old = types.ModuleType("trusted_historical_traffic_adapter")
    exec(compile(source, "<historical traffic adapter>", "exec"), old.__dict__)
    graph = network._load_graphml(str(ROOT / "data/whu_road_network.graphml"))
    drive_graph = get_routing_index(graph).for_mode("drive").graph
    kwargs = {"fetched_at_epoch": snapshot["fetched_at_epoch"]}
    before = old.match_traffic_roads(drive_graph, snapshot["roads"], **kwargs)
    after = live_traffic.match_traffic_roads(drive_graph, snapshot["roads"], **kwargs)
    old_edges, new_edges = penalized_edges(before), penalized_edges(after)
    provider_status_counts = {
        str(status): sum(road.get("status") == status for road in snapshot["roads"])
        for status in range(5)
    }
    return {
        "scope": "single provider snapshot; aggregate diagnostic only",
        "fetched_at": snapshot["fetched_at"], "roads": len(snapshot["roads"]),
        "baseline_commit": BASELINE, "baseline_adapter_sha256": digest(source),
        "current_adapter_sha256": digest((ROOT / "spatial/live_traffic.py").read_bytes()),
        "graph_sha256": digest((ROOT / "data/whu_road_network.graphml").read_bytes()),
        "snapshot_sha256": digest(json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                                              separators=(",", ":")).encode("utf-8")),
        "provider_status_counts": provider_status_counts,
        "provider_slow_roads": sum(road.get("status") in (2, 3, 4) for road in snapshot["roads"]),
        "before": summary(before), "after": summary(after),
        "old_penalized_edges": len(old_edges), "new_penalized_edges": len(new_edges),
        "same_penalized_edges": len(old_edges & new_edges),
        "new_edges_reverse_of_old": sum((v, u, key) in old_edges for u, v, key in new_edges - old_edges),
        "old_edges_reverse_of_new": sum((v, u, key) in new_edges for u, v, key in old_edges - new_edges),
        "direction_geometry_inconsistent": sum(
            row.get("direction_check") == "angle_geometry_inconsistent" for row in after["roads"]),
        "current_route_replay": route_effect_summary(drive_graph, after["conditions"]),
        "limitations": ["single observation; no independent field ground truth",
                        "match counts and opposite edges do not establish direction correctness",
                        "route replay uses fixed POI anchors, not surveyed driving trips",
                        "raw provider geometry is not included in this report"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path, help="private local provider cache")
    source.add_argument("--fetch-live", action="store_true",
                        help="perform one provider query using the configured Web Service key")
    parser.add_argument("--output", type=Path, required=True, help="new aggregate JSON file")
    args = parser.parse_args()
    if args.fetch_live:
        import config

        config.AMAP_TRAFFIC_ENABLED = True
        with tempfile.TemporaryDirectory(prefix="amap-route-replay-") as folder:
            live_traffic._cache_path = lambda: Path(folder) / "snapshot.json"
            snapshot = live_traffic.fetch_live_traffic(force=True)
            if snapshot.get("status") != "ok" or snapshot.get("freshness") != "fresh":
                raise RuntimeError("fresh provider snapshot unavailable")
            result = compare(snapshot)
            result["acquisition"] = "single fresh provider response; cache stayed in temporary directory"
    else:
        snapshot = live_traffic._read_cache(args.snapshot)
        if snapshot is None:
            raise ValueError("invalid provider cache")
        result = compare(snapshot)
        result["acquisition"] = "supplied provider cache; no network query"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
