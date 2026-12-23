from types import SimpleNamespace

from agents.conditional_route_metrics import (
    ConditionalRouteMetricDependencies,
    conditional_prefix_distance_m,
    conditional_prefix_durations,
    conditional_route_option,
)


class _Graph:
    def get_edge_data(self, u, v, key):
        return {(1, 2, 0): {"length": 120.0}}.get((u, v, key))


class _RoutingIndex:
    def __init__(self, graph):
        self.graph = graph

    def for_mode(self, _mode):
        return self


def _dependencies():
    graph = _Graph()
    temporal = SimpleNamespace(
        _duration_penalties=lambda *_args: {"factor": 1},
        _edge_duration_seconds=lambda _graph, _edge, _mode, _penalties: 12.5,
    )
    return ConditionalRouteMetricDependencies(
        get_routing_index=lambda _snapshot: _RoutingIndex(graph),
        temporal_routing=temporal,
    )


def _route(edges):
    return {"mode": "walk", "recommended_edge_ids": edges, "route_state": {}}


def test_shared_prefix_metrics_use_each_frozen_context():
    routes = [
        {"label": "open", "route": _route([(1, 2, 0), (2, 3, 0)])},
        {"label": "fallback", "route": _route([(1, 2, 0), (2, 4, 0)])},
    ]
    contexts = {
        "open": {"_route_graph_snapshot": object(), "_route_conditions_snapshot": []},
        "fallback": {"_route_graph_snapshot": object(), "_route_conditions_snapshot": []},
    }

    assert conditional_prefix_durations(
        routes, contexts, dependencies=_dependencies(),
    ) == {"open": 12.5, "fallback": 12.5}
    assert conditional_prefix_distance_m(
        routes, contexts, dependencies=_dependencies(),
    ) == 120.0


def test_conditional_route_option_copies_only_executable_route_fields():
    source = {"mode": "walk", "route_state": {"ok": True}, "internal": object()}

    result = conditional_route_option(source)

    assert result == {"mode": "walk", "route_state": {"ok": True}}
    assert result["route_state"] is not source["route_state"]
