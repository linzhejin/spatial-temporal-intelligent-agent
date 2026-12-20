"""Guard the synthetic replay's construction and independent edge inspection."""
import networkx as nx
import pytest

from experiments import scene_constraint_replay as replay


def test_pair_selection_is_reproducible_and_does_not_reuse_anchors():
    anchors = [{"poi_id": f"poi_{i:03}", "node_id": i} for i in range(12)]
    pairs = replay.selected_pairs(anchors, seed=7, count=5)
    assert pairs == replay.selected_pairs(list(reversed(anchors)), seed=7, count=5)
    assert len({item[0] for pair in pairs for item in pair}) == 10
    with pytest.raises(ValueError, match="insufficient"):
        replay.selected_pairs(anchors, count=7)


def test_simulated_scenarios_are_distinct_and_never_fabricate_real_source():
    edge = (1, 2, 0)
    active = replay.simulated_event(edge, "active_walk")
    other = replay.simulated_event(edge, "other_mode")
    expired = replay.simulated_event(edge, "expired")
    future = replay.simulated_event(edge, "future")
    assert active["source"]["kind"] == "simulated_evaluation"
    assert active["start_time"] < replay.DEPARTURE < active["end_time"]
    assert other["affected_modes"] == ["drive"]
    assert expired["end_time"] < replay.DEPARTURE < future["start_time"]
    with pytest.raises(ValueError, match="unknown"):
        replay.simulated_event(edge, "unlisted")


def test_independent_inspection_checks_continuity_and_known_closed_edge():
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=100)
    graph.add_edge(2, 3, key=0, length=200)
    result = replay.check_path(graph, [[1, 2, 0], [2, 3, 0]], 1, 3, {(2, 3, 0)})
    assert result == {"valid_chain": True, "known_prohibited_edges": [[2, 3, 0]], "length_m": 300}
    assert not replay.check_path(graph, [[2, 3, 0]], 1, 3, set())["valid_chain"]
    assert not replay.check_path(graph, [[1, 2, 9]], 1, 3, set())["valid_chain"]
