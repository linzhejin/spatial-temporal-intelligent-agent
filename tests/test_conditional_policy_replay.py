import json
import hashlib
from pathlib import Path

from experiments.conditional_policy_replay_v1 import run_replay


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "conditional_policy_replay_v1"
    / "scenarios.json"
)


def test_late_observation_is_rejected_by_event_and_manual_policies():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = run_replay.run(data)
    late_rows = {
        row["policy"]: row
        for row in rows
        if row["case_id"] == "evidence_arrives_late"
    }

    for policy in (
        "event_driven_baseline",
        "fixed_manual_query",
        "production_scheduler",
    ):
        assert late_rows[policy]["shared_prefix_cutoff_s"] == 60
        assert late_rows[policy]["route_choice"] == "fallback"
        assert late_rows[policy]["reason_code"] == "observation_arrived_after_fork"


def test_event_and_manual_policies_share_synthetic_observation_timeline():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = run_replay.run(data)
    paired = {
        row["policy"]: row
        for row in rows
        if row["case_id"] == "material_open_before_fork"
    }

    assert paired["event_driven_baseline"]["event_timeline"] == paired[
        "fixed_manual_query"
    ]["event_timeline"]
    assert paired["fixed_manual_query"]["event_timeline"] == paired[
        "production_scheduler"
    ]["event_timeline"]
    assert paired["event_driven_baseline"]["shared_prefix_cutoff_s"] == paired[
        "production_scheduler"
    ]["shared_prefix_cutoff_s"]
    assert paired["event_driven_baseline"]["query_attempts"] == 0
    assert paired["fixed_manual_query"]["query_attempts"] == 1
    assert all(row["manual_query_cost_model"] == "unmodeled" for row in paired.values())
    comparison = run_replay.summarize(rows, data["cases"])["comparison_scope"]
    assert comparison["efficiency_comparison"].startswith("not fair")
    fingerprints = run_replay.summarize(rows, data["cases"])["input_fingerprints"]
    assert fingerprints["scenario_file"]["sha256"] == hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()
    assert all(len(item["sha256"]) == 64 for item in fingerprints.values())


def test_replay_uses_absolute_production_response_deadline(monkeypatch):
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    production_synthesize = run_replay.synthesize_policy

    def deadline_with_safety_margin(*args, **kwargs):
        policy = production_synthesize(*args, **kwargs)
        if policy["verification_schedule"]["response_deadline_epoch"] is not None:
            policy["verification_schedule"]["response_deadline_epoch"] = 1010.0
        policy["observation_cutoff_epoch"] = 1060.0
        return policy

    monkeypatch.setattr(run_replay, "synthesize_policy", deadline_with_safety_margin)
    rows = run_replay.run(data)
    material = {
        row["policy"]: row
        for row in rows
        if row["case_id"] == "material_open_before_fork"
    }

    for policy in (
        "event_driven_baseline",
        "fixed_manual_query",
        "production_scheduler",
    ):
        assert material[policy]["shared_prefix_cutoff_s"] == 10
        assert material[policy]["route_choice"] == "fallback"
