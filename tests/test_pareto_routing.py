import networkx as nx
import pytest

from spatial.pareto_routing import ParetoSearchIncomplete, pareto_shortest_paths


def test_label_setting_returns_nondominated_routes_including_unsupported_tradeoff():
    graph = nx.MultiDiGraph()
    graph.add_edge("s", "a", key="a1", costs=(1, 6))
    graph.add_edge("a", "t", key="a2", costs=(0, 0))
    graph.add_edge("s", "b", key="b1", costs=(6, 1))
    graph.add_edge("b", "t", key="b2", costs=(0, 0))
    graph.add_edge("s", "c", key="c1", costs=(3, 5))
    graph.add_edge("c", "t", key="c2", costs=(0, 0))
    graph.add_edge("s", "d", key="d1", costs=(4, 6))
    graph.add_edge("d", "t", key="d2", costs=(0, 0))

    result = pareto_shortest_paths(
        graph, "s", "t", lambda _u, _v, _key, data: data["costs"],
        objective_count=2,
    )

    assert {tuple(item["costs"]) for item in result["routes"]} == {
        (1.0, 6.0), (3.0, 5.0), (6.0, 1.0),
    }
    unsupported = next(item for item in result["routes"] if item["costs"] == (3.0, 5.0))
    assert unsupported["edges"] == [("s", "c", "c1"), ("c", "t", "c2")]
    assert result["complete"] is True


def test_label_setting_keeps_exact_parallel_edge_and_honors_vector_budget():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, costs=(10, 1))
    graph.add_edge(1, 2, key=1, costs=(5, 3))
    graph.add_edge(2, 3, key=0, costs=(5, 1))

    result = pareto_shortest_paths(
        graph, 1, 3, lambda _u, _v, _key, data: data["costs"],
        objective_count=2, max_costs=(12, 5),
    )

    assert len(result["routes"]) == 1
    assert result["routes"][0]["edges"] == [(1, 2, 1), (2, 3, 0)]
    assert result["routes"][0]["costs"] == (10.0, 4.0)


def test_label_setting_reports_incomplete_instead_of_returning_a_partial_frontier():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, costs=(1, 3))
    graph.add_edge(1, 2, key=1, costs=(2, 2))
    graph.add_edge(1, 2, key=2, costs=(3, 1))

    with pytest.raises(ParetoSearchIncomplete):
        pareto_shortest_paths(
            graph, 1, 2, lambda _u, _v, _key, data: data["costs"],
            objective_count=2, max_labels=2,
        )
