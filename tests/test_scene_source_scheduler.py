from agents.scene_source_scheduler import choose_next_source


def test_scheduler_prefers_source_that_covers_most_missing_route_facts():
    result = choose_next_source(
        required_facts={"road", "effect", "validity"},
        known_facts={"road"},
        candidates=[
            {"source_id": "web", "capabilities": ["effect"], "max_latency_s": 4},
            {"source_id": "notice", "capabilities": ["effect", "validity"],
             "max_latency_s": 6},
        ],
        mode="walk", remaining_time_s=8, remaining_queries=2,
    )

    assert result["status"] == "scheduled"
    assert result["source_id"] == "notice"
    assert result["covers"] == ["effect", "validity"]
    assert result["independence_status"] == "unknown"


def test_scheduler_uses_latency_as_tiebreaker_without_trust_weights():
    result = choose_next_source(
        required_facts={"road", "closure"}, known_facts={"road"},
        candidates=[
            {"source_id": "slow", "capabilities": ["closure"], "max_latency_s": 5,
             "trust_level": "A"},
            {"source_id": "fast", "capabilities": ["closure"], "max_latency_s": 2,
             "trust_level": "C"},
        ],
        mode="drive", remaining_time_s=8, remaining_queries=1,
    )

    assert result["source_id"] == "fast"
    assert result["ranking_rule"] == "new_facts_desc_then_latency_asc_then_source_id"


def test_scheduler_rejects_inapplicable_duplicate_late_and_unavailable_sources():
    result = choose_next_source(
        required_facts={"road", "state"}, known_facts={"road"},
        candidates=[
            {"source_id": "walk-only", "capabilities": ["state"], "modes": ["walk"],
             "max_latency_s": 1},
            {"source_id": "same-lineage", "capabilities": ["state"],
             "max_latency_s": 1, "lineage_id": "already-seen"},
            {"source_id": "late", "capabilities": ["state"], "max_latency_s": 9},
            {"source_id": "down", "capabilities": ["state"], "max_latency_s": 1,
             "available": False},
        ],
        mode="drive", remaining_time_s=8, remaining_queries=2,
        attempted_lineage_ids={"already-seen"},
    )

    assert result["status"] == "no_eligible_source"
    assert result["reason"] == "no_available_source_covers_missing_facts_before_deadline"


def test_scheduler_stops_when_facts_are_resolved_or_budget_is_empty():
    resolved = choose_next_source(
        required_facts={"road", "state"}, known_facts={"road", "state"},
        candidates=[], mode="walk", remaining_time_s=10, remaining_queries=2,
    )
    exhausted = choose_next_source(
        required_facts={"road", "state"}, known_facts={"road"},
        candidates=[{"source_id": "web", "capabilities": ["state"], "max_latency_s": 1}],
        mode="walk", remaining_time_s=10, remaining_queries=0,
    )

    assert resolved["status"] == "not_needed"
    assert exhausted["status"] == "budget_exhausted"
