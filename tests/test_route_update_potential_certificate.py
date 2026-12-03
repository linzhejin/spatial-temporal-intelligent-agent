from experiments.route_update_potential_certificate import (
    build_replay_report,
    certify_unchanged_shortest_path,
    shortest_path,
)


def test_synthetic_4_od_by_6_update_replay_only_certifies_dijkstra_optimal_paths():
    report = build_replay_report()

    assert report["planned_cases"] == report["completed_cases"] == 24
    assert report["certificate_count"] == 12
    assert report["certificate_fallback_count"] == 12
    assert report["unsafe_certificate_cases"] == []
    assert all(row["certificate_safe_against_dijkstra"] for row in report["records"])


def test_potential_certificate_catches_two_discounts_that_only_jointly_create_shortcut():
    old_graph = {
        (0, 1): 5, (1, 3): 5,
        (0, 2): 12, (2, 3): 12,
    }
    old_cost, old_path = shortest_path(old_graph, 0, 3)

    first_discount = {**old_graph, (0, 2): 4}
    second_discount = {**old_graph, (2, 3): 4}
    joint_discounts = {**old_graph, (0, 2): 4, (2, 3): 4}

    assert shortest_path(first_discount, 0, 3)[0] == old_cost
    assert shortest_path(second_discount, 0, 3)[0] == old_cost
    assert shortest_path(joint_discounts, 0, 3)[0] < old_cost
    assert certify_unchanged_shortest_path(
        old_graph, joint_discounts, old_path, 0, 3,
    )["certified"] is False


def test_certificate_fails_closed_for_negative_costs_and_changed_edges_outside_labels():
    old_graph = {(0, 1): 1, (1, 2): 1}
    _, old_path = shortest_path(old_graph, 0, 2)

    negative = {**old_graph, (0, 2): -1}
    disconnected_new_edge = {**old_graph, (8, 9): 0.5}

    assert certify_unchanged_shortest_path(old_graph, negative, old_path, 0, 2)["reason"] == "invalid_input"
    assert certify_unchanged_shortest_path(
        old_graph, disconnected_new_edge, old_path, 0, 2,
    )["reason"] == "changed_edge_outside_old_potential_domain"


def test_certificate_preserves_parallel_multigraph_edge_keys_and_checks_new_edges():
    old_graph = {
        (0, 1, 0): 2, (0, 1, 1): 9,
        (1, 2, 0): 3, (0, 2, 0): 8,
    }
    old_cost, old_path = shortest_path(old_graph, 0, 2)
    assert old_cost == 5
    assert old_path == [(0, 1, 0), (1, 2, 0)]

    non_improving_parallel_edge = {**old_graph, (0, 1, 2): 2.25}
    improving_parallel_edge = {**old_graph, (0, 1, 2): 1.5}

    safe = certify_unchanged_shortest_path(
        old_graph, non_improving_parallel_edge, old_path, 0, 2,
    )
    unsafe_to_reuse = certify_unchanged_shortest_path(
        old_graph, improving_parallel_edge, old_path, 0, 2,
    )

    assert safe["certified"] is True
    assert shortest_path(non_improving_parallel_edge, 0, 2)[0] == old_cost
    assert unsafe_to_reuse["certified"] is False
    assert unsafe_to_reuse["reason"] == "potential_violated"
    assert shortest_path(improving_parallel_edge, 0, 2)[0] < old_cost
