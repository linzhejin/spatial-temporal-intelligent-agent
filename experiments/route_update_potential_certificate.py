"""Proof-oriented replay for a conservative shortest-path maintenance certificate.

This is an offline research prototype. It does not change the production route
reuse policy. The exact shortest-path search on each updated graph is retained
as an oracle in this replay.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path
from typing import Mapping

Edge = tuple[int, ...]
Graph = Mapping[Edge, float]


def _valid_weights(graph: Graph) -> bool:
    return all(
        isinstance(edge, tuple) and len(edge) in (2, 3)
        and isinstance(weight, (int, float))
        and math.isfinite(float(weight)) and float(weight) >= 0
        for edge, weight in graph.items()
    )


def shortest_path(graph: Graph, start: int, target: int) -> tuple[float, list[Edge]]:
    """Return an exact Dijkstra path for a finite, non-negative edge map."""
    if not _valid_weights(graph):
        raise ValueError("graph must contain finite non-negative edge weights")
    adjacency: dict[int, list[tuple[int, Edge, float]]] = {}
    for edge, weight in graph.items():
        u, v = edge[:2]
        adjacency.setdefault(u, []).append((v, edge, float(weight)))
    distances = {start: 0.0}
    previous_edge: dict[int, Edge] = {}
    queue = [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances.get(node):
            continue
        if node == target:
            break
        for neighbor, edge, weight in adjacency.get(node, []):
            candidate = distance + weight
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                previous_edge[neighbor] = edge
                heapq.heappush(queue, (candidate, neighbor))
    if target not in distances:
        return math.inf, []
    path = []
    node = target
    while node != start:
        edge = previous_edge[node]
        path.append(edge)
        node = edge[0]
    path.reverse()
    return distances[target], path


def _distances_to_target(graph: Graph, target: int) -> dict[int, float]:
    reverse: dict[int, list[tuple[int, float]]] = {}
    for edge, weight in graph.items():
        u, v = edge[:2]
        reverse.setdefault(v, []).append((u, float(weight)))
    distances = {target: 0.0}
    queue = [(0.0, target)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances.get(node):
            continue
        for predecessor, weight in reverse.get(node, []):
            candidate = distance + weight
            if candidate < distances.get(predecessor, math.inf):
                distances[predecessor] = candidate
                heapq.heappush(queue, (candidate, predecessor))
    return distances


def certify_unchanged_shortest_path(
    old_graph: Graph,
    new_graph: Graph,
    old_path: list[Edge],
    start: int,
    target: int,
    *,
    tolerance: float = 1e-9,
) -> dict:
    """Certify that ``old_path`` remains optimal after an edge-cost update.

    The certificate is deliberately sufficient rather than complete. It
    requires the old path to remain feasible at exactly its old cost and checks
    every changed edge against the old distance-to-target potential.
    """
    result = {"certified": False, "reason": "invalid_input"}
    if not _valid_weights(old_graph) or not _valid_weights(new_graph):
        return result
    if (not old_path or any(not isinstance(edge, tuple) or len(edge) not in (2, 3)
                            for edge in old_path)
            or old_path[0][0] != start or old_path[-1][1] != target):
        return result
    if any(left[1] != right[0] for left, right in zip(old_path, old_path[1:])):
        return result
    if any(edge not in old_graph for edge in old_path):
        return result

    baseline_cost, exact_old_path = shortest_path(old_graph, start, target)
    old_path_cost = sum(float(old_graph[edge]) for edge in old_path)
    if not math.isfinite(baseline_cost) or not math.isclose(
        old_path_cost, baseline_cost, rel_tol=tolerance, abs_tol=tolerance,
    ):
        return {**result, "reason": "old_path_not_exact_shortest"}

    if any(edge not in new_graph for edge in old_path):
        return {**result, "reason": "old_path_no_longer_feasible",
                "baseline_cost": baseline_cost}
    updated_path_cost = sum(float(new_graph[edge]) for edge in old_path)
    if not math.isclose(updated_path_cost, baseline_cost,
                        rel_tol=tolerance, abs_tol=tolerance):
        return {**result, "reason": "old_path_cost_changed",
                "baseline_cost": baseline_cost,
                "updated_path_cost": updated_path_cost}

    labels = _distances_to_target(old_graph, target)
    changed_edges = {
        edge for edge in set(old_graph) | set(new_graph)
        if edge not in old_graph or edge not in new_graph
        or not math.isclose(float(old_graph[edge]), float(new_graph[edge]),
                            rel_tol=tolerance, abs_tol=tolerance)
    }
    for edge in changed_edges:
        if edge not in new_graph:  # Removing an edge cannot violate a lower bound.
            continue
        u, v = edge[:2]
        if u not in labels or v not in labels:
            return {**result, "reason": "changed_edge_outside_old_potential_domain",
                    "baseline_cost": baseline_cost,
                    "changed_edge": list(edge)}
        # Old shortest-distance labels are a feasible potential iff every
        # changed edge has non-negative reduced cost under the new graph.
        reduced_cost = float(new_graph[edge]) + labels[v] - labels[u]
        if reduced_cost < -tolerance:
            return {**result, "reason": "potential_violated",
                    "baseline_cost": baseline_cost,
                    "changed_edge": list(edge),
                    "reduced_cost": reduced_cost}

    return {
        "certified": True,
        "reason": "old_path_remains_optimal",
        "baseline_cost": baseline_cost,
        "updated_path_cost": updated_path_cost,
        "old_path": [list(edge) for edge in old_path],
        "exact_old_path": [list(edge) for edge in exact_old_path],
        "changed_edge_count": len(changed_edges),
    }


def _case_graph(offset: int) -> tuple[dict[Edge, float], int, int]:
    s, a, b, t, x, y = (offset + n for n in range(6))
    return {
        (s, a): 2, (a, t): 2,
        (s, b): 3, (b, t): 3,
        (a, b): 1,
        (s, x): 12, (x, t): 12,
        (x, y): 1, (y, t): 11,
    }, s, t


def build_replay_report() -> dict:
    records = []
    pair_offsets = [0, 10, 20, 30]
    update_classes = (
        "off_path_closure", "on_path_closure", "off_path_slowdown",
        "on_path_slowdown", "non_improving_shortcut",
        "improving_shortcut",
    )
    for pair_index, offset in enumerate(pair_offsets, start=1):
        old_graph, start, target = _case_graph(offset)
        baseline_cost, old_path = shortest_path(old_graph, start, target)
        off_path_edge = (offset + 4, offset + 5)
        on_path_edge = old_path[0]
        for update_class in update_classes:
            updated = dict(old_graph)
            if update_class == "off_path_closure":
                updated.pop(off_path_edge)
            elif update_class == "on_path_closure":
                updated.pop(on_path_edge)
            elif update_class == "off_path_slowdown":
                updated[off_path_edge] += 5
            elif update_class == "on_path_slowdown":
                updated[on_path_edge] += 1
            elif update_class == "non_improving_shortcut":
                updated[(start, target)] = baseline_cost + 2
            elif update_class == "improving_shortcut":
                updated[(start, target)] = baseline_cost - 1

            certificate = certify_unchanged_shortest_path(
                old_graph, updated, old_path, start, target,
            )
            updated_cost, updated_path = shortest_path(updated, start, target)
            certificate_safe = (
                not certificate["certified"]
                or math.isclose(updated_cost, baseline_cost, rel_tol=1e-9, abs_tol=1e-9)
            )
            records.append({
                "od_pair": f"od-{pair_index}",
                "start_node": start,
                "target_node": target,
                "update_class": update_class,
                "certificate": certificate,
                "oracle_cost": updated_cost if math.isfinite(updated_cost) else None,
                "oracle_path": [list(edge) for edge in updated_path],
                "certificate_safe_against_dijkstra": certificate_safe,
            })

    return {
        "run_type": "synthetic_proof_oriented_development_replay",
        "formal_ready": False,
        "origin_destination_pairs": len(pair_offsets),
        "update_classes": list(update_classes),
        "planned_cases": len(pair_offsets) * len(update_classes),
        "completed_cases": len(records),
        "certificate_count": sum(row["certificate"]["certified"] for row in records),
        "certificate_fallback_count": sum(not row["certificate"]["certified"] for row in records),
        "unsafe_certificate_cases": [
            row["od_pair"] + ":" + row["update_class"]
            for row in records if not row["certificate_safe_against_dijkstra"]
        ],
        "records": records,
        "limitations": [
            "合成有向图，仅验证证书的充分条件与回退行为，不是校园路网实验。",
            "更新图上的 Dijkstra 只作为离线 oracle；此报告不声称减少生产系统耗时。",
            "尚未接入多目标代价、硬约束图、事件数据库或生产证明存储。",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_replay_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "run_type", "formal_ready", "planned_cases", "completed_cases",
        "certificate_count", "certificate_fallback_count", "unsafe_certificate_cases",
    )}, ensure_ascii=False, indent=2))
    return 1 if report["unsafe_certificate_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
