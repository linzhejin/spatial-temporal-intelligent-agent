"""Pairing and production-scheduler checks for the v2 diagnostic replay."""

import json
from pathlib import Path

from experiments.conditional_policy_replay_v2.run_replay import run


ROOT = Path(__file__).resolve().parents[1]
V1_SCENARIOS = ROOT / "experiments/conditional_policy_replay_v1/scenarios.json"
V2_SCENARIOS = ROOT / "experiments/conditional_policy_replay_v2/scenarios.json"


def test_v2_preserves_all_v1_inputs_and_pairs_every_case():
    v1 = json.loads(V1_SCENARIOS.read_text(encoding="utf-8"))
    v2 = json.loads(V2_SCENARIOS.read_text(encoding="utf-8"))
    assert v2["cases"][:15] == v1["cases"]
    assert len(v1["cases"]) == 15
    assert len(v2["cases"]) == 17

    rows, summary = run(v2)

    assert len(rows) == 34
    assert summary["case_denominator"] == 17
    assert summary["policy_rows_including_upstream_failures"] == 34
    assert summary["outcomes"]["legacy_threshold_v1"]["denominator_cases"] == 17
    assert summary["outcomes"]["finite_scenario_worst_case_fallback_gap_v2"][
        "denominator_cases"
    ] == 17
    assert summary["outcomes"]["legacy_threshold_v1"]["upstream_failure_rows"] == 2
    assert summary["outcomes"]["finite_scenario_worst_case_fallback_gap_v2"][
        "upstream_failure_rows"
    ] == 2
    assert summary["archived_v1_rule_baseline_check"][
        "matches_archived_v1_production_scheduler"
    ] is True
    assert summary["archived_v1_rule_baseline_check"]["query_attempts"] == 11


def test_v2_counterexamples_change_query_offer_for_the_stated_reasons():
    data = json.loads(V2_SCENARIOS.read_text(encoding="utf-8"))
    rows, summary = run(data)
    by_pair = {}
    for row in rows:
        by_pair.setdefault(row["case_id"], {})[row["policy"]] = row

    small_gap = by_pair["v2_small_positive_gap_below_legacy_threshold"]
    assert small_gap["legacy_threshold_v1"]["query_offered"] is False
    assert small_gap["finite_scenario_worst_case_fallback_gap_v2"]["query_offered"] is True
    assert small_gap["finite_scenario_worst_case_fallback_gap_v2"][
        "worst_case_fallback_gap_m"
    ] == 50

    closed_only = by_pair["v2_closed_only_branch_has_lower_distance"]
    assert closed_only["legacy_threshold_v1"]["query_offered"] is False
    assert closed_only["finite_scenario_worst_case_fallback_gap_v2"]["query_offered"] is True
    assert closed_only["finite_scenario_worst_case_fallback_gap_v2"][
        "route_choice"
    ] == "closed"
    assert summary["paired_cases_with_query_offer_change"] == 2
