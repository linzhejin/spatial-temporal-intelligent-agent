from experiments.terrain_candidate_srtm_v1.audit_candidates import summarize_candidates


def test_summary_separates_resolution_confidence_and_extreme_local_slopes():
    records = [
        {
            "network_bindings": [{"edge_id": [1, 2, 0]}],
            "length_m": 100.0,
            "road_name": "长路",
            "terrain": {
                "grade_abs_pct": 4.0,
                "grade_p90_pct": 8.0,
                "confidence": "medium",
                "verification_status": "derived_unverified",
            },
        },
        {
            "network_bindings": [{"edge_id": [2, 3, 0]}],
            "length_m": 20.0,
            "road_name": "短路",
            "terrain": {
                "grade_abs_pct": 9.0,
                "grade_p90_pct": 120.0,
                "confidence": "low",
                "verification_status": "derived_unverified",
            },
        },
        {
            "network_bindings": [{"edge_id": [3, 4, 0]}],
            "length_m": 10.0,
            "road_name": None,
            "terrain": {
                "grade_abs_pct": None,
                "grade_p90_pct": None,
                "confidence": "unknown",
                "verification_status": "derived_unverified",
            },
        },
    ]

    summary = summarize_candidates(records, resolution_m=30.0)

    assert summary["edge_count"] == 3
    assert summary["numeric_grade_count"] == 2
    assert summary["confidence_counts"] == {"medium": 1, "low": 1, "unknown": 1}
    assert summary["length_scale_counts"] == {
        "under_one_resolution": 2,
        "one_to_three_resolutions": 0,
        "at_least_three_resolutions": 1,
        "unknown_length": 0,
    }
    assert summary["local_slope_threshold_counts"] == {
        "p90_at_least_25_pct": 1,
        "p90_at_least_60_pct": 1,
        "p90_at_least_100_pct": 1,
    }
    assert summary["high_local_slope_low_confidence_count"] == 1
    assert summary["verification_status_counts"] == {"derived_unverified": 3}
