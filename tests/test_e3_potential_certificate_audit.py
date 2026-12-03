from experiments.e3_potential_certificate_audit import evaluate_variant


def test_potential_audit_records_safe_additional_reuse_and_falls_back_when_needed():
    import networkx as nx

    old_graph = nx.MultiDiGraph()
    old_graph.add_edge(0, 1, key=0, length=2.0)
    old_graph.add_edge(1, 2, key=0, length=3.0)
    old_graph.add_edge(0, 2, key=0, length=8.0)
    non_improving = old_graph.copy()
    non_improving.add_edge(0, 1, key=1, length=2.25)
    safe_result = evaluate_variant(
        old_graph, non_improving, 0, 2,
        {"requires_full_search": True, "full_search_reason": "new_edge_available"},
    )

    improving = old_graph.copy()
    improving.add_edge(0, 1, key=1, length=1.5)
    fallback_result = evaluate_variant(
        old_graph, improving, 0, 2,
        {"requires_full_search": True, "full_search_reason": "new_edge_available"},
    )

    assert safe_result["potential_certificate"]["certified"] is True
    assert safe_result["additional_safe_reuse"] is True
    assert safe_result["full_graph_delta_reference"]["reuse_path"] is False
    assert safe_result["additional_safe_reuse_vs_full_graph_delta"] is True
    assert safe_result["potential_matches_oracle"] is True
    assert fallback_result["potential_certificate"]["certified"] is False
    assert fallback_result["potential_matches_oracle"] is True
