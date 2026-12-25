import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/decision_relevant_source_scheduler_v1/run_experiment.py"
SPEC = importlib.util.spec_from_file_location("decision_scheduler_experiment", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_replay_contrasts_field_count_with_minimax_route_regret():
    result = MODULE._build()
    assert result["current_scheduler"]["source_id"] == "公开通知检索"
    assert result["decision_relevant_scheduler"]["8"]["status"] == "retain_contingency"
    assert result["decision_relevant_scheduler"]["8"]["baseline"]["worst_case_route_regret_m"] == 321.3
    assert result["decision_relevant_scheduler"]["20"]["status"] == "retain_contingency"
    assert result["adaptive_scheduler"]["8"]["action"] == "execute_contingency"
    assert result["adaptive_scheduler"]["16"]["action"] == "execute_contingency"
    assert result["adaptive_scheduler"]["20"]["source_id"] == "公开通知检索"
    assert result["adaptive_scheduler"]["20"]["query_count"] == 2
    assert result["adaptive_scheduler"]["20"]["worst_case_route_regret_m"] == 0
    assert result["adaptive_scheduler"]["20"]["worst_case_elapsed_s"] == 17
    assert result["checks"] == {
        "baseline_count_scheduler_prefers_notice": True,
        "one_query_is_not_enough_at_20s": True,
        "adaptive_policy_keeps_contingency_at_8s": True,
        "adaptive_policy_keeps_contingency_at_16s": True,
        "adaptive_policy_uses_two_sources_at_20s": True,
        "adaptive_policy_reduces_modeled_regret_to_zero": True,
        "adaptive_policy_uses_seventeen_second_worst_case_path": True,
        "detour_uses_production_route_distance": True,
        "route_outputs_match_verification_summary": True,
        "algorithm_uses_no_probabilities": True,
    }


def test_public_research_page_is_generated_from_the_same_experiment_page():
    public_page = MODULE.ROOT / "static/research/multisource-route-policy.html"
    assert public_page.is_file()
    assert public_page.read_text(encoding="utf-8") == MODULE.PAGE.read_text(encoding="utf-8")
    page = public_page.read_text(encoding="utf-8")
    assert "没有接入线上路线调度" in page
    assert "构造输入" in page


def test_scheduler_rejects_non_scalar_scenario_answers():
    try:
        MODULE.choose_decision_relevant_source(
            scenarios=[{"scenario_id": "a", "facts": {}, "route_costs_m": {"route": 10}}],
            candidates=[{"source_id": "bad", "fields": ["x"], "max_latency_s": 1,
                         "answers_by_scenario": {"a": {"x": {"nested": "value"}}}}],
            mode="walk", remaining_time_s=2,
        )
    except ValueError as error:
        assert "finite JSON scalar" in str(error)
    else:
        raise AssertionError("non-scalar source outcomes must fail validation")
