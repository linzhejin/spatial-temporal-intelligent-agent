"""State and path policy components for network-based place reachability."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx

from spatial.routing import MODE_SPEEDS_KMH


@dataclass(frozen=True)
class _ReachabilitySearchState:
    graph: object
    filtered_graph: object
    start_node: object
    start_name: str
    start_access: dict
    start_access_distance: float
    route_distance_limit: float | None
    route_duration_limit: float | None
    known_tagged_steps_filtered: int
    avoid_steps_requested: bool
    scope_distance: float | None
    scope_duration: float | None
    road_penalties: dict
    conditions_applied: object
    active_conditions: list

@dataclass(frozen=True)
class _ReachabilityCandidatePool:
    query: str
    subcategories: list[str]
    activities: list[str]
    places: list[dict]
    online_dining: dict

@dataclass(frozen=True)
class _ReachabilityPathPolicy:
    """Choose and verify a candidate path under distance and time limits."""
    graph: object
    start_node: object
    mode: str
    by_time: bool
    max_distance: float
    max_time: float | None
    start_access_distance: float
    route_distance_limit: float | None
    route_duration_limit: float | None
    scope_distance: float | None
    scope_duration: float | None
    road_penalties: dict

    @property
    def meters_per_minute(self):
        return MODE_SPEEDS_KMH[self.mode] * 1000.0 / 60.0

    def selected_edge_metrics(self, u, v, edges, prefer_time=None):
        from spatial.routing import _edge_duration_min

        choices = []
        for key, data in edges.items():
            length = float(data["length"])
            duration = _edge_duration_min(data, self.mode, self.road_penalties.get((u, v, key)))
            if not math.isfinite(length) or length < 0 or not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid edge length or duration")
            choices.append((length, duration))
        if not choices:
            raise ValueError("missing road edge")
        prefer_time = self.by_time if prefer_time is None else prefer_time
        return min(choices, key=(lambda item: (item[1], item[0])) if prefer_time else
                   (lambda item: (item[0], item[1])))

    def path_weight(self, u, v, edges):
        length, duration = self.selected_edge_metrics(u, v, edges)
        return duration if self.by_time else length

    def satisfies_route_budget(self, distance, duration):
        return ((self.route_distance_limit is None or distance <= self.route_distance_limit + 0.15)
                and (self.route_duration_limit is None
                     or round(duration, 1) * 60 <= self.route_duration_limit + 3))

    def search_paths(self):
        start_access_time = self.start_access_distance / self.meters_per_minute
        cutoff = max(0.0, (self.max_time - start_access_time) if self.by_time
                     else (self.max_distance - self.start_access_distance))
        paths = nx.single_source_dijkstra(
            self.graph, self.start_node, cutoff=cutoff, weight=self.path_weight,
        )[1]
        fastest_bounds = (nx.single_source_dijkstra_path_length(
            self.graph, self.start_node, cutoff=(self.route_duration_limit + 6) / 60,
            weight=lambda u, v, edges: self.selected_edge_metrics(u, v, edges, True)[1],
        ) if not self.by_time and self.route_duration_limit is not None else None)
        shortest_bounds = (nx.single_source_dijkstra_path_length(
            self.graph, self.start_node, cutoff=self.route_distance_limit + 0.15,
            weight=lambda u, v, edges: self.selected_edge_metrics(u, v, edges, False)[0],
        ) if self.by_time and self.route_distance_limit is not None else None)
        return paths, fastest_bounds, shortest_bounds

    def _path_metrics(self, path):
        path_metrics = [self.selected_edge_metrics(u, v, self.graph.get_edge_data(u, v))
                        for u, v in zip(path, path[1:])]
        return sum(item[0] for item in path_metrics), sum(item[1] for item in path_metrics)

    def _graph_budget_limits(self, access_total, access_duration_s):
        distance_limit = None if self.by_time else self.max_distance - access_total
        duration_limit = ((self.max_time - access_total / self.meters_per_minute) * 60
                          if self.by_time else None)
        if self.scope_duration is not None:
            scope_limit = self.scope_duration - access_duration_s
            duration_limit = (min(duration_limit, scope_limit)
                              if duration_limit is not None else scope_limit)
        if self.scope_distance is not None:
            scope_limit = self.scope_distance - access_total
            distance_limit = (min(distance_limit, scope_limit)
                              if distance_limit is not None else scope_limit)
        if self.route_distance_limit is not None:
            distance_limit = (min(distance_limit, self.route_distance_limit)
                              if distance_limit is not None else self.route_distance_limit)
        if self.route_duration_limit is not None:
            duration_limit = (min(duration_limit, self.route_duration_limit)
                              if duration_limit is not None else self.route_duration_limit)
        return distance_limit, duration_limit

    def _budget_path_metrics(self, node, access_total, access_duration_s):
        from spatial.routing import _budgeted_path

        distance_limit, duration_limit = self._graph_budget_limits(
            access_total, access_duration_s,
        )
        if ((distance_limit is not None and distance_limit < 0)
                or (duration_limit is not None and duration_limit < 0)):
            return None

        def path_result(edges):
            metrics = [self.selected_edge_metrics(u, v, {key: self.graph[u][v][key]})
                       for u, v, key in edges]
            distance = sum(item[0] for item in metrics)
            duration = sum(item[1] for item in metrics)
            if (self.satisfies_route_budget(distance, duration)
                    and (self.by_time or distance + access_total <= self.max_distance + 1e-9)
                    and (self.scope_distance is None
                         or distance + access_total <= self.scope_distance + 1e-9)
                    and (self.scope_duration is None
                         or duration * 60.0 + access_duration_s <= self.scope_duration + 1e-9)
                    and (not self.by_time or duration + access_total / self.meters_per_minute
                         <= self.max_time + 1e-9)):
                return distance, duration
            return None

        search_args = {
            "mode": self.mode, "penalty_map": self.road_penalties,
            "duration_penalty_map": self.road_penalties,
            "edge_weight": self.path_weight,
            "max_distance_m": distance_limit,
            "max_duration_s": duration_limit,
        }
        first = _budgeted_path(self.graph, self.start_node, node, **search_args)
        if first is None:
            return None
        first_result = path_result(first[1])
        if first_result is not None:
            feasible = [first_result]
        else:
            frontier = _budgeted_path(
                self.graph, self.start_node, node, return_frontier=True, **search_args,
            )
            feasible = [value for candidate in frontier
                        if (value := path_result(candidate["edges"])) is not None]
        if not feasible:
            return None
        return min(
            feasible, key=(lambda item: (item[1], item[0])) if self.by_time else
            (lambda item: (item[0], item[1])),
        )

    def candidate_metrics(self, path, node, access_distance):
        distance, duration = self._path_metrics(path)
        access_total = self.start_access_distance + access_distance
        access_duration_s = access_total / self.meters_per_minute * 60.0
        within_scope = (self.scope_distance is None
                        or distance + access_total <= self.scope_distance + 1e-9)
        within_time = (self.scope_duration is None
                       or duration * 60.0 + access_duration_s <= self.scope_duration + 1e-9)
        constrained = any(value is not None for value in (
            self.route_distance_limit, self.route_duration_limit,
            self.scope_distance, self.scope_duration,
        ))
        if constrained and (not self.satisfies_route_budget(distance, duration)
                            or not within_scope or not within_time):
            if ((not self.by_time and self.route_distance_limit is not None
                 and distance > self.route_distance_limit + 0.15)
                    or (self.by_time and self.route_duration_limit is not None
                        and round(duration, 1) * 60 > self.route_duration_limit + 3)):
                return None
            return self._budget_path_metrics(node, access_total, access_duration_s)
        return distance, duration
