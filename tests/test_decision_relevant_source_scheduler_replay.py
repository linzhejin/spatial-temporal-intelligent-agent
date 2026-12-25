import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/decision_relevant_source_scheduler_v1/run_experiment.py"
SPEC = importlib.util.spec_from_file_location("decision_scheduler_experiment", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_replay_contrasts_field_count_with_route_decision_reduction():
    result = MODULE._build()
    assert result["current_scheduler"]["source_id"] == "公开通知检索"
    assert result["decision_relevant_scheduler"]["8"]["status"] == "retain_contingency"
    assert result["decision_relevant_scheduler"]["20"]["source_id"] == "现场核实"
    assert result["checks"] == {
        "baseline_count_scheduler_prefers_notice": True,
        "short_deadline_keeps_contingency": True,
        "longer_deadline_selects_field_review": True,
        "detour_uses_production_route_distance": True,
        "algorithm_uses_no_probabilities": True,
    }


def test_scheduler_rejects_non_scalar_scenario_answers():
    try:
        MODULE.choose_decision_relevant_source(
            scenarios=[{"scenario_id": "a", "facts": {}, "route_id": "r",
                        "reachable": True, "route_cost_m": 10}],
            candidates=[{"source_id": "bad", "fields": ["x"], "max_latency_s": 1,
                         "answers_by_scenario": {"a": {"x": {"nested": "value"}}}}],
            mode="walk", remaining_time_s=2,
        )
    except ValueError as error:
        assert "finite JSON scalar" in str(error)
    else:
        raise AssertionError("non-scalar source outcomes must fail validation")
