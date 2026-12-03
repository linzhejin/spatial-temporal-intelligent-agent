"""Compare route-reuse certificates on frozen campus data.

This is a development diagnostic using synthetic changes on the checked-in
campus graph. It is not evidence about observed road events or runtime benefit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import networkx as nx

from agents.execution_dependencies import can_reuse_exact_shortest_path
from experiments.e3_campus_diagnostic import (
    DATA_DIR,
    REFERENCE_SAMPLES,
    _make_variants,
    _poi_coordinates,
    _select_production_decision,
    _shortest_route,
    _source_hashes,
)
from experiments.route_update_potential_certificate import (
    certify_unchanged_shortest_path,
)

ROOT = Path(__file__).resolve().parents[1]
_COST_REL_TOL = 1e-10
_COST_ABS_TOL = 1e-6


def _edge_weights(graph: nx.MultiDiGraph) -> dict[tuple, float]:
    weights = {}
    for u, v, key, attrs in graph.edges(keys=True, data=True):
        value = float(attrs["length"])
        if value < 0 or not math.isfinite(value):
            raise ValueError("campus graph edge lengths must be finite and non-negative")
        weights[(u, v, key)] = value
    return weights


def _same_cost(left, right) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=_COST_REL_TOL, abs_tol=_COST_ABS_TOL)


def evaluate_variant(
    old_graph: nx.MultiDiGraph,
    new_graph: nx.MultiDiGraph,
    start: int,
    target: int,
    change: dict,
) -> dict:
    """Compare three reuse decisions with exact Dijkstra on the updated graph."""
    old_route = _shortest_route(old_graph, start, target)
    if old_route is None:
        raise ValueError("old graph must contain a route for the potential audit")
    oracle_route = _shortest_route(new_graph, start, target)
    potential = certify_unchanged_shortest_path(
        _edge_weights(old_graph),
        _edge_weights(new_graph),
        [tuple(edge) for edge in old_route["edge_ids"]],
        start,
        target,
    )

    if change["requires_full_search"]:
        production = {
            "reuse_path": False,
            "reason": change["full_search_reason"],
        }
    else:
        production = _select_production_decision(
            change,
            old_edge_ids=old_route["edge_ids"],
            start_node=start,
            end_node=target,
        )

    full_graph_delta = can_reuse_exact_shortest_path(
        old_effective_graph=old_graph,
        new_effective_graph=new_graph,
        old_edge_ids=old_route["edge_ids"],
        start_node=start,
        end_node=target,
        strategy="shortest",
        old_exact_optimality_proven=True,
        same_mode_constraints_and_endpoints=True,
    )

    oracle_cost = oracle_route["cost_m"] if oracle_route else None
    potential_cost = (
        old_route["cost_m"] if potential["certified"]
        else oracle_cost
    )
    production_cost = (
        old_route["cost_m"] if production["reuse_path"]
        else oracle_cost
    )
    full_graph_delta_cost = (
        old_route["cost_m"] if full_graph_delta["reuse_path"]
        else oracle_cost
    )
    return {
        "old_path_cost_m": old_route["cost_m"],
        "oracle_cost_m": oracle_cost,
        "production_rule": production,
        "production_matches_oracle": _same_cost(production_cost, oracle_cost),
        "full_graph_delta_reference": full_graph_delta,
        "full_graph_delta_matches_oracle": _same_cost(full_graph_delta_cost, oracle_cost),
        "potential_certificate": potential,
        "potential_matches_oracle": _same_cost(potential_cost, oracle_cost),
        "additional_safe_reuse": bool(
            potential["certified"] and not production["reuse_path"]
        ),
        "additional_safe_reuse_vs_full_graph_delta": bool(
            potential["certified"] and not full_graph_delta["reuse_path"]
        ),
    }


def _make_audit_variants(graph: nx.MultiDiGraph, route: dict) -> dict[str, tuple]:
    """Add one safe new-edge case to the seven established E3 variants."""
    variants = _make_variants(graph, route)
    start, target = route["nodes"][0], route["nodes"][-1]
    old, new = graph.copy(), graph.copy()
    existing_keys = new.get_edge_data(start, target, default={})
    numeric_keys = [key for key in existing_keys if type(key) is int]
    new_key = max(numeric_keys, default=-1) + 1
    new_edge = (start, target, new_key)
    # The new direct edge is deliberately longer than the old optimum. This
    # checks whether a potential can prove that a graph addition is harmless.
    new.add_edge(start, target, key=new_key, length=route["cost_m"] + 1.0)
    change = {
        "changed_edge_ids": [list(new_edge)],
        "previously_closed_edge_ids": [],
        "current_closed_edge_ids": [],
        "requires_full_search": True,
        "full_search_reason": "new_edge_available",
    }
    variants["non_improving_shortcut"] = (old, new, change)
    return variants


def _load_frozen_walk_graph_offline() -> nx.MultiDiGraph:
    """Load the checked-in graph through production overlays without network access."""
    graph_path = DATA_DIR / "whu_road_network.graphml"
    if not graph_path.is_file():
        raise FileNotFoundError("checked-in campus graph is required; no download is allowed")

    from spatial import network
    from spatial.routing_index import get_routing_index

    previous_graph = network._G
    previous_coverage = network._annotation_coverage_rate
    previous_cache_path = network._cache_path
    previous_download = network._download_network

    def refuse_download(_bbox=None):
        raise RuntimeError("offline potential audit refused an OSM download")

    with tempfile.TemporaryDirectory(prefix="e3-potential-graph-") as temp_dir:
        isolated_cache = Path(temp_dir) / graph_path.name
        shutil.copyfile(graph_path, isolated_cache)
        network._G = None
        network._cache_path = lambda: str(isolated_cache)
        network._download_network = refuse_download
        try:
            graph = network.load_or_download_network()
            return get_routing_index(graph).for_mode("walk").graph.copy()
        finally:
            network._G = previous_graph
            network._annotation_coverage_rate = previous_coverage
            network._cache_path = previous_cache_path
            network._download_network = previous_download


def build_campus_audit_report() -> dict:
    graph = _load_frozen_walk_graph_offline()
    samples = json.loads(REFERENCE_SAMPLES.read_text(encoding="utf-8"))["samples"]
    from spatial import network
    from spatial.coord_transform import gcj02_to_wgs84
    from spatial.poi import get_poi

    rows = []
    for sample in samples:
        start_poi = get_poi(sample["start"], fuzzy=False)
        end_poi = get_poi(sample["end"], fuzzy=False)
        if not start_poi or not end_poi:
            rows.append({"sample_id": sample["id"], "status": "missing_poi"})
            continue

        start_lng, start_lat = gcj02_to_wgs84(*_poi_coordinates(start_poi))
        end_lng, end_lat = gcj02_to_wgs84(*_poi_coordinates(end_poi))
        start_node = network.get_nearest_node(graph, start_lng, start_lat)
        end_node = network.get_nearest_node(graph, end_lng, end_lat)
        base_route = _shortest_route(graph, start_node, end_node)
        if base_route is None:
            rows.append({
                "sample_id": sample["id"],
                "status": "unreachable_after_node_snap",
                "start_node": start_node,
                "end_node": end_node,
            })
            continue

        variants = []
        for name, (old_graph, new_graph, change) in _make_audit_variants(graph, base_route).items():
            result = evaluate_variant(old_graph, new_graph, start_node, end_node, change)
            variants.append({"variant": name, **result})
        rows.append({
            "sample_id": sample["id"],
            "scenario": sample.get("scenario"),
            "status": "evaluated",
            "start_node": start_node,
            "end_node": end_node,
            "baseline_route_length_m": base_route["cost_m"],
            "baseline_route_edge_count": len(base_route["edge_ids"]),
            "variants": variants,
        })

    evaluated_rows = [row for row in rows if row["status"] == "evaluated"]
    variants = [variant for row in evaluated_rows for variant in row["variants"]]
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for variant in variants:
        by_variant[variant["variant"]].append(variant)

    hashes = _source_hashes()
    for relative in (
        "experiments/e3_potential_certificate_audit.py",
        "experiments/route_update_potential_certificate.py",
    ):
        path = ROOT / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "report_version": "e3-potential-certificate-campus-audit-v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_scope": "development_diagnostic_only",
        "formal_ready": False,
        "campus_truth": False,
        "production_latency_claim": False,
        "method": (
            "For each frozen OD and synthetic graph update, compare the current "
            "closure-only reuse rule, the existing full-graph-delta reference "
            "predicate, and a distance-potential certificate against exact "
            "Dijkstra on the updated graph."
        ),
        "limitations": [
            "The road graph and OD anchors are frozen campus inputs, but all eight updates are synthetic graph perturbations; the non-improving shortcut is deliberately constructed to be longer than the old optimum.",
            "The OD pairs are previously used development samples, not a blind or field-verified set.",
            "Potential labels are recomputed per case in this audit; it makes no end-to-end latency or production-readiness claim.",
            "A passed certificate establishes route-cost optimality under the encoded graph weights, not physical accessibility or current road truth.",
        ],
        "dataset_hashes": hashes,
        "graph": {
            "walk_node_count": graph.number_of_nodes(),
            "walk_directed_edge_count": graph.number_of_edges(),
        },
        "summary": {
            "sample_count": len(samples),
            "evaluated_od_count": len(evaluated_rows),
            "planned_case_count": len(samples) * len(by_variant),
            "completed_case_count": len(variants),
            "production_rule_reuse_count": sum(
                bool(row["production_rule"]["reuse_path"]) for row in variants
            ),
            "full_graph_delta_reference_reuse_count": sum(
                bool(row["full_graph_delta_reference"]["reuse_path"]) for row in variants
            ),
            "potential_certificate_count": sum(
                bool(row["potential_certificate"]["certified"]) for row in variants
            ),
            "additional_safe_reuse_count": sum(
                bool(row["additional_safe_reuse"]) for row in variants
            ),
            "production_oracle_mismatch_count": sum(
                not row["production_matches_oracle"] for row in variants
            ),
            "full_graph_delta_oracle_mismatch_count": sum(
                not row["full_graph_delta_matches_oracle"] for row in variants
            ),
            "potential_oracle_mismatch_count": sum(
                not row["potential_matches_oracle"] for row in variants
            ),
            "additional_safe_reuse_vs_full_graph_delta_count": sum(
                bool(row["additional_safe_reuse_vs_full_graph_delta"])
                for row in variants
            ),
            "by_variant": {
                name: {
                    "cases": len(group),
                    "production_reuse": sum(bool(row["production_rule"]["reuse_path"])
                                             for row in group),
                    "full_graph_delta_reference_reuse": sum(
                        bool(row["full_graph_delta_reference"]["reuse_path"])
                        for row in group
                    ),
                    "potential_certified": sum(bool(row["potential_certificate"]["certified"])
                                               for row in group),
                    "additional_safe_reuse": sum(bool(row["additional_safe_reuse"])
                                                  for row in group),
                    "additional_safe_reuse_vs_full_graph_delta": sum(
                        bool(row["additional_safe_reuse_vs_full_graph_delta"])
                        for row in group
                    ),
                    "certificate_decline_reasons": dict(Counter(
                        row["potential_certificate"]["reason"] for row in group
                        if not row["potential_certificate"]["certified"]
                    )),
                }
                for name, group in sorted(by_variant.items())
            },
        },
        "samples": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output
    if output.exists():
        parser.error(f"refusing to overwrite existing report: {output}")
    report = build_campus_audit_report()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    summary = report["summary"]
    print(json.dumps({"report": str(output), **summary}, ensure_ascii=False, indent=2))
    return 0 if (
        summary["completed_case_count"] == summary["planned_case_count"]
        and summary["production_oracle_mismatch_count"] == 0
        and summary["full_graph_delta_oracle_mismatch_count"] == 0
        and summary["potential_oracle_mismatch_count"] == 0
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
