from experiments.official_notice_route_replay_v1.replay import build_replay_result


def test_public_notice_is_normalized_and_replayed_through_project_route_method():
    result = build_replay_result()

    assert result["source_record"]["record_id"] == "WHU-2025-CONSTRUCTION-01"
    assert result["source_record"]["observation_time"] is None
    assert result["source_record"]["validity"]["precision"] == "calendar_day"
    assert result["source_to_route_mapping"]["candidate_directed_edge_count"] > 0
    assert result["source_to_route_mapping"]["runtime_event_inserted"] is False

    official = result["official_notice_route"]
    assert official["comparison"]["baseline_recommended_edges_on_closed_roads"] == 0
    assert official["baseline"]["recommended_edges"] == official["during_notice"]["recommended_edges"]

    sensitivity = result["route_sensitivity_case"]
    assert sensitivity["not_a_notice_prescribed_od"] is True
    assert sensitivity["comparison"]["baseline_recommended_edges_on_closed_roads"] > 0
    assert sensitivity["comparison"]["active_recommended_edges_on_closed_roads"] == 0
    assert sensitivity["comparison"]["active_minus_baseline_m"] > 0
    assert sensitivity["comparison"]["expired_route_restores_baseline"] is True
