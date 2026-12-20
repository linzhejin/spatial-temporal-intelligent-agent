"""Compare a historic and current traffic matcher on one supplied snapshot.

The provider snapshot is obtained separately and is never published by this
tool. This is an observational diagnostic, not independent direction truth.
The baseline must be a trusted local commit because its Python code is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial import live_traffic, network  # noqa: E402
from spatial.routing_index import get_routing_index  # noqa: E402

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
    return {
        "scope": "single provider snapshot; aggregate diagnostic only",
        "fetched_at": snapshot["fetched_at"], "roads": len(snapshot["roads"]),
        "baseline_commit": BASELINE, "baseline_adapter_sha256": digest(source),
        "current_adapter_sha256": digest((ROOT / "spatial/live_traffic.py").read_bytes()),
        "graph_sha256": digest((ROOT / "data/whu_road_network.graphml").read_bytes()),
        "snapshot_sha256": digest(json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                                              separators=(",", ":")).encode("utf-8")),
        "before": summary(before), "after": summary(after),
        "old_penalized_edges": len(old_edges), "new_penalized_edges": len(new_edges),
        "same_penalized_edges": len(old_edges & new_edges),
        "new_edges_reverse_of_old": sum((v, u, key) in old_edges for u, v, key in new_edges - old_edges),
        "old_edges_reverse_of_new": sum((v, u, key) in new_edges for u, v, key in old_edges - new_edges),
        "direction_geometry_inconsistent": sum(
            row.get("direction_check") == "angle_geometry_inconsistent" for row in after["roads"]),
        "limitations": ["single observation; no independent field ground truth",
                        "match counts and opposite edges do not establish direction correctness",
                        "raw provider geometry is not included in this report"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="private local provider cache")
    parser.add_argument("--output", type=Path, required=True, help="new aggregate JSON file")
    args = parser.parse_args()
    snapshot = live_traffic._read_cache(args.snapshot)
    if snapshot is None:
        raise ValueError("invalid provider cache")
    result = compare(snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
