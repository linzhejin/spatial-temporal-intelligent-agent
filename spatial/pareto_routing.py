"""Exact, bounded label-setting search for additive multiobjective routes.

The search returns one path for every nondominated objective vector. Per-node
dominance removes inferior prefixes; independent reverse-Dijkstra lower bounds
guide the queue and allow already dominated goal regions to be pruned.
"""

from __future__ import annotations

import heapq
import itertools
import math

import networkx as nx


class ParetoSearchIncomplete(ValueError):
    """Raised when a label cap prevents a complete Pareto frontier."""

    def __init__(self, message: str, *, labels_generated: int):
        super().__init__(message)
        self.labels_generated = labels_generated


def _dominates(left, right) -> bool:
    return all(a <= b for a, b in zip(left, right))


def _edge_vector(value, objective_count: int) -> tuple[float, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != objective_count:
        raise ValueError("edge objective vector has the wrong dimension")
    costs = tuple(float(item) for item in value)
    if any(not math.isfinite(item) or item < 0 for item in costs):
        raise ValueError("edge objective costs must be finite and nonnegative")
    return costs


def _reverse_lower_bounds(graph, end_node, edge_vectors, objective_count):
    reverse_graphs = [nx.DiGraph() for _ in range(objective_count)]
    for reverse_graph in reverse_graphs:
        reverse_graph.add_nodes_from(graph.nodes)
    for edge, costs in edge_vectors.items():
        u, v, _key = edge
        for objective_index, reverse_graph in enumerate(reverse_graphs):
            weight = costs[objective_index]
            previous = reverse_graph.get_edge_data(v, u)
            if previous is None or weight < previous["weight"]:
                reverse_graph.add_edge(v, u, weight=weight)

    bounds = []
    for reverse_graph in reverse_graphs:
        bounds.append(nx.single_source_dijkstra_path_length(
            reverse_graph, end_node, weight="weight",
        ))
    return bounds


def pareto_shortest_paths(
    graph,
    start_node,
    end_node,
    edge_objectives,
    *,
    objective_count: int,
    max_costs=None,
    max_labels: int = 50_000,
) -> dict:
    """Compute all nondominated paths for additive nonnegative edge vectors.

    ``edge_objectives(u, v, key, data)`` must return one nonnegative cost per
    objective. ``max_costs`` optionally supplies componentwise hard upper
    bounds. If the label cap is reached, no partial frontier is returned.

    Returned edge IDs preserve the exact directed MultiDiGraph edge key.
    """
    if isinstance(objective_count, bool) or not isinstance(objective_count, int) or objective_count < 1:
        raise ValueError("objective_count must be a positive integer")
    if max_labels < 1:
        raise ValueError("max_labels must be positive")
    if start_node not in graph or end_node not in graph:
        raise nx.NodeNotFound("start or end node is absent from the routing graph")

    if max_costs is not None:
        if not isinstance(max_costs, (tuple, list)) or len(max_costs) != objective_count:
            raise ValueError("max_costs has the wrong dimension")
        max_costs = tuple(float(item) for item in max_costs)
        if any(math.isnan(item) or item < 0 for item in max_costs):
            raise ValueError("max_costs must be nonnegative and cannot contain NaN")

    edge_vectors = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        edge_vectors[(u, v, key)] = _edge_vector(
            edge_objectives(u, v, key, data), objective_count,
        )

    lower_bounds = _reverse_lower_bounds(
        graph, end_node, edge_vectors, objective_count,
    )
    if any(start_node not in bound for bound in lower_bounds):
        return {"complete": True, "labels_generated": 1, "routes": []}

    labels = [{
        "node": start_node,
        "costs": (0.0,) * objective_count,
        "previous": None,
        "edge": None,
        "active": True,
    }]
    at_node = {start_node: [0]}
    sequence = itertools.count()
    start_priority = tuple(bound[start_node] for bound in lower_bounds)
    queue = [(start_priority, next(sequence), 0)]

    def reconstruct(label_index):
        nodes = [labels[label_index]["node"]]
        edges = []
        while labels[label_index]["previous"] is not None:
            label = labels[label_index]
            edges.append(label["edge"])
            label_index = label["previous"]
            nodes.append(labels[label_index]["node"])
        nodes.reverse()
        edges.reverse()
        return nodes, edges

    while queue:
        _priority, _sequence, label_index = heapq.heappop(queue)
        current = labels[label_index]
        if not current["active"]:
            continue
        node = current["node"]
        if any(node not in bound for bound in lower_bounds):
            continue
        optimistic = tuple(
            current["costs"][i] + lower_bounds[i][node]
            for i in range(objective_count)
        )

        goal_labels = at_node.get(end_node, [])
        if any(labels[index]["active"] and _dominates(
                labels[index]["costs"], optimistic) for index in goal_labels):
            continue
        if node == end_node:
            continue

        for _u, next_node, key, _data in graph.out_edges(node, keys=True, data=True):
            edge = (node, next_node, key)
            edge_costs = edge_vectors[edge]
            next_costs = tuple(a + b for a, b in zip(current["costs"], edge_costs))
            if max_costs is not None and any(
                    value > limit for value, limit in zip(next_costs, max_costs)):
                continue
            if any(next_node not in bound for bound in lower_bounds):
                continue
            next_optimistic = tuple(
                next_costs[i] + lower_bounds[i][next_node]
                for i in range(objective_count)
            )
            if any(labels[index]["active"] and _dominates(
                    labels[index]["costs"], next_optimistic) for index in goal_labels):
                continue

            existing = at_node.get(next_node, [])
            if any(labels[index]["active"] and _dominates(
                    labels[index]["costs"], next_costs) for index in existing):
                continue

            remaining = []
            for index in existing:
                old = labels[index]
                if old["active"] and _dominates(next_costs, old["costs"]):
                    old["active"] = False
                elif old["active"]:
                    remaining.append(index)

            if len(labels) >= max_labels:
                raise ParetoSearchIncomplete(
                    "多目标路线搜索达到标签上限，无法确认完整的非支配路线集合。",
                    labels_generated=len(labels),
                )
            next_index = len(labels)
            labels.append({
                "node": next_node,
                "costs": next_costs,
                "previous": label_index,
                "edge": edge,
                "active": True,
            })
            remaining.append(next_index)
            at_node[next_node] = remaining
            heapq.heappush(queue, (next_optimistic, next(sequence), next_index))

    routes = []
    for index in at_node.get(end_node, []):
        label = labels[index]
        if not label["active"]:
            continue
        nodes, edges = reconstruct(index)
        routes.append({"nodes": nodes, "edges": edges, "costs": label["costs"]})
    routes.sort(key=lambda item: item["costs"])
    return {"complete": True, "labels_generated": len(labels), "routes": routes}
