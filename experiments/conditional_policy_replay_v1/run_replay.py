"""Deterministic paired synthetic replay through the production scheduler."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.conditional_execution import synthesize_policy  # noqa: E402


DATA_PATH = Path(__file__).with_name("scenarios.json")
SCHEDULER_PATH = ROOT / "agents" / "conditional_execution.py"
OUTCOMES = ("verified_open", "verified_closed", "unknown")
UNCERTAIN_EDGE = [[2, 3, 0]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _route(profile: dict, strategy: str) -> dict:
    route = {
        "mode": "walk",
        "duration_min": profile["duration_min"],
        "recommended_edge_ids": profile["edges"],
        "route_state": {
            "start": {"name": "A"}, "end": {"name": "B"},
            "strategy": {"name": strategy},
        },
        "route_verification": {"status": "pass"},
    }
    if profile.get("distance_m") is not None:
        route["distance_m"] = profile["distance_m"]
        route["recommended_length_m"] = profile["distance_m"]
    else:
        route["distance_m"] = None
    return route


def _prepared() -> list[tuple[str, str, dict]]:
    base = {"start": {"name": "A"}, "end": {"name": "B"},
            "mode": "walk", "strategy": "shortest", "departure_time": None}
    return [
        ("open", "verified_open", {**base, "constraints": {"excluded_edge_ids": []}}),
        ("closed", "verified_closed", {
            **base, "constraints": {"excluded_edge_ids": UNCERTAIN_EDGE},
        }),
        ("fallback", "unknown", {
            **base, "constraints": {"excluded_edge_ids": UNCERTAIN_EDGE},
        }),
    ]


def _production_schedule(case: dict, *, budget: int) -> dict:
    open_route = _route(case["open"], case["strategy"])
    fallback_route = _route(case["fallback"], case["strategy"])
    evaluated = [
        {"label": "open", "route": open_route},
        {"label": "closed", "route": fallback_route},
        {"label": "fallback", "route": fallback_route},
    ]
    prefix_s = float(case["prefix_duration_s"])
    return synthesize_policy(
        question="synthetic road state",
        prepared=_prepared(),
        evaluated=evaluated,
        fallback_label="fallback",
        departure_epoch=1000.0,
        deadline_epoch=1000.0 + 60 * 60,
        prefix_duration_s={outcome: prefix_s for outcome in ("open", "closed", "fallback")},
        prefix_distance_m=float(case["prefix_distance_m"]),
        verification_budget=budget,
    )


def _valid_observation(case: dict, *, cutoff_s: float | None) -> bool:
    observation = case.get("information_event") or {}
    if (observation.get("outcome") not in OUTCOMES[:2]
            or observation.get("at_s") is None
            or not observation.get("location_reliable")
            or not observation.get("route_version_unchanged")):
        return False
    arrival_s = float(observation["at_s"])
    if cutoff_s is None or arrival_s > cutoff_s:
        return False
    return True


def _resolved_choice(case: dict, *, cutoff_s: float | None, may_check: bool) -> tuple[str, int]:
    observation = case.get("information_event") or {}
    attempted = int(may_check)
    if not may_check or not _valid_observation(case, cutoff_s=cutoff_s):
        return "fallback", attempted
    return ("open" if observation["outcome"] == "verified_open" else "fallback"), attempted


def _row(case: dict, policy: str, schedule_status: str, choice: str,
         query_attempts: int, reroutes: int = 0,
         cutoff_s: float | None = None) -> dict:
    truth = case["truth_at_fork"]
    observation = case.get("information_event") or {}
    timeline = []
    if observation.get("at_s") is not None:
        timeline.append({
            "at_s": observation["at_s"], "kind": observation.get("source"),
            "outcome": observation.get("outcome"),
        })
    if case.get("blocked_upstream"):
        reason = case["blocked_upstream"]
    elif policy == "adopted_events_only":
        reason = "adopted_event_known_at_start" if case.get("adopted_event_at_start") else "no_adopted_event_at_start"
    elif policy == "event_driven_baseline":
        if observation.get("outcome") in OUTCOMES[:2] and observation.get("at_s") is not None:
            if cutoff_s is not None and observation.get("at_s") > cutoff_s:
                reason = "observation_arrived_after_fork"
            elif not observation.get("location_reliable") or not observation.get("route_version_unchanged"):
                reason = "location_or_version_gate_failed"
            else:
                reason = "same_report_replanned_from_current"
        else:
            reason = "no_matching_user_message"
    elif query_attempts == 0 and schedule_status in {"not_needed", "budget_exhausted"}:
        reason = schedule_status
    elif observation.get("outcome") == "unknown" or observation.get("at_s") is None:
        reason = "no_matching_observation_before_deadline"
    elif not observation.get("location_reliable"):
        reason = "location_unreliable"
    elif not observation.get("route_version_unchanged"):
        reason = "route_or_event_version_changed"
    elif cutoff_s is not None and observation.get("at_s") > cutoff_s:
        reason = "observation_arrived_after_fork"
    elif observation.get("outcome") == "verified_closed":
        reason = "closed_report_keeps_fallback"
    else:
        reason = "open_report_selects_open_branch"
    return {
        "case_id": case["id"],
        "policy": policy,
        "schedule_status": schedule_status,
        "reason_code": reason,
        "event_timeline": json.dumps(timeline, ensure_ascii=False, separators=(",", ":")),
        "query_attempts": query_attempts,
        "manual_query_cost_model": "unmodeled",
        "server_replan_attempts": reroutes,
        "truth_at_fork": truth,
        "reported_outcome": observation.get("outcome"),
        "shared_prefix_cutoff_s": cutoff_s,
        "route_choice": choice,
        "route_action": "no_route" if choice == "no_route" else (
            "select_open_branch" if choice == "open" else "retain_fallback"
        ),
        "no_route": choice == "no_route",
        "unsafe_open": choice == "open" and truth == "verified_closed",
        "fallback_when_open": choice == "fallback" and truth == "verified_open",
        "information_arrival_s": observation.get("at_s"),
    }


def run(data: dict, *, distance_threshold_override: float | None = None) -> list[dict]:
    thresholds = data["engineering_thresholds"]
    previous = {
        "CONDITIONAL_MIN_ETA_SAVING_S": os.environ.get("CONDITIONAL_MIN_ETA_SAVING_S"),
        "CONDITIONAL_MIN_DISTANCE_SAVING_M": os.environ.get(
            "CONDITIONAL_MIN_DISTANCE_SAVING_M"
        ),
    }
    os.environ["CONDITIONAL_MIN_ETA_SAVING_S"] = "60"
    os.environ["CONDITIONAL_MIN_DISTANCE_SAVING_M"] = str(
        thresholds["minimum_distance_saving_m"]
        if distance_threshold_override is None else distance_threshold_override
    )
    rows = []
    try:
        for case in data["cases"]:
            blocked = case.get("blocked_upstream")
            if blocked:
                choice = "no_route" if blocked == "fallback_route_unreachable" else "fallback"
                rows.append(_row(case, "adopted_events_only", blocked, choice, 0))
                rows.append(_row(case, "event_driven_baseline", blocked, choice, 0))
                rows.append(_row(case, "fixed_manual_query", blocked, choice, 0))
                rows.append(_row(case, "production_scheduler", blocked, choice, 0))
                rows.append(_row(case, "ablation_thresholds_zero", blocked, choice, 0))
                rows.append(_row(case, "ablation_budget_zero", blocked, choice, 0))
                continue

            base_policy = _production_schedule(
                case, budget=data["shared_manual_budget_per_case"],
            )
            base_schedule = base_policy["verification_schedule"]
            response_deadline = base_schedule.get("response_deadline_epoch")
            cutoff_epoch = (
                response_deadline if response_deadline is not None
                else base_policy["observation_cutoff_epoch"]
            )
            cutoff_s = max(0.0, float(cutoff_epoch) - 1000.0)

            initial_event = case.get("adopted_event_at_start")
            initial_choice = "open" if initial_event == "verified_open" else "fallback"
            rows.append(_row(case, "adopted_events_only", "not_applicable",
                             initial_choice, 0))

            information = case.get("information_event") or {}
            message_valid = _valid_observation(case, cutoff_s=cutoff_s)
            message_choice = (
                "open" if message_valid and information["outcome"] == "verified_open"
                else "fallback"
            )
            message_replans = int(message_valid and float(information["at_s"]) > 0)
            rows.append(_row(case, "event_driven_baseline", "same_information_event",
                             message_choice, 0, message_replans, cutoff_s))

            fixed_choice, fixed_queries = _resolved_choice(
                case, cutoff_s=cutoff_s, may_check=True,
            )
            fixed_replans = int(
                fixed_choice != "no_route"
                and _valid_observation(case, cutoff_s=cutoff_s)
                and cutoff_s > 0
            )
            rows.append(_row(case, "fixed_manual_query", "always_ask_once",
                             fixed_choice, fixed_queries, fixed_replans, cutoff_s))

            schedule_status = base_schedule["status"]
            may_check = schedule_status in {
                "scheduled", "manual_optional", "predeparture_only",
            } and base_schedule["query_budget"] > 0
            scheduled_choice, scheduled_queries = _resolved_choice(
                case, cutoff_s=cutoff_s, may_check=may_check,
            )
            rows.append(_row(case, "production_scheduler", schedule_status,
                             scheduled_choice, scheduled_queries,
                             int(may_check and _valid_observation(case, cutoff_s=cutoff_s)
                                 and schedule_status != "predeparture_only"), cutoff_s))

            previous_distance = os.environ["CONDITIONAL_MIN_DISTANCE_SAVING_M"]
            os.environ["CONDITIONAL_MIN_DISTANCE_SAVING_M"] = "0"
            no_threshold_schedule = _production_schedule(
                case, budget=data["shared_manual_budget_per_case"],
            )
            no_threshold_deadline = no_threshold_schedule["verification_schedule"].get(
                "response_deadline_epoch"
            )
            no_threshold_cutoff_s = max(0.0, float(
                no_threshold_deadline if no_threshold_deadline is not None
                else no_threshold_schedule["observation_cutoff_epoch"]
            ) - 1000.0)
            no_threshold_state = no_threshold_schedule["verification_schedule"]
            no_threshold_may_check = no_threshold_state["status"] in {
                "scheduled", "manual_optional", "predeparture_only",
            } and no_threshold_state["query_budget"] > 0
            no_threshold_choice, no_threshold_queries = _resolved_choice(
                case, cutoff_s=no_threshold_cutoff_s, may_check=no_threshold_may_check,
            )
            rows.append(_row(case, "ablation_thresholds_zero",
                             no_threshold_state["status"], no_threshold_choice,
                             no_threshold_queries,
                             int(no_threshold_may_check and _valid_observation(
                                 case, cutoff_s=no_threshold_cutoff_s,
                             ) and no_threshold_state["status"] != "predeparture_only"),
                             no_threshold_cutoff_s))
            os.environ["CONDITIONAL_MIN_DISTANCE_SAVING_M"] = previous_distance

            no_budget_schedule = _production_schedule(case, budget=0)
            no_budget_deadline = no_budget_schedule["verification_schedule"].get(
                "response_deadline_epoch"
            )
            no_budget_cutoff_s = max(0.0, float(
                no_budget_deadline if no_budget_deadline is not None
                else no_budget_schedule["observation_cutoff_epoch"]
            ) - 1000.0)
            no_budget_choice, no_budget_queries = _resolved_choice(
                case, cutoff_s=no_budget_cutoff_s,
                may_check=no_budget_schedule["verification_schedule"]["query_budget"] > 0,
            )
            rows.append(_row(
                case, "ablation_budget_zero",
                no_budget_schedule["verification_schedule"]["status"],
                no_budget_choice, no_budget_queries, 0, no_budget_cutoff_s,
            ))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return rows


def summarize(rows: list[dict], cases: list[dict]) -> dict:
    total = len(cases)
    policies = {}
    for policy in sorted({row["policy"] for row in rows}):
        sample = [row for row in rows if row["policy"] == policy]
        policies[policy] = {
            "denominator_cases": total,
            "rows_including_blocked_failures": len(sample),
            "manual_query_attempts": sum(row["query_attempts"] for row in sample),
            "server_replan_attempts": sum(row["server_replan_attempts"] for row in sample),
            "unsafe_open_routes": sum(row["unsafe_open"] for row in sample),
            "fallback_when_truth_open": sum(row["fallback_when_open"] for row in sample),
            "unreachable_cases": sum(row["no_route"] for row in sample),
            "schedule_status_counts": {
                status: sum(row["schedule_status"] == status for row in sample)
                for status in sorted({row["schedule_status"] for row in sample})
            },
        }
    return {
        "version": "conditional-policy-replay-v1",
        "evidence_class": "synthetic only; not a field or supplier evaluation",
        "cases_denominator": total,
        "comparison_scope": {
            "shared_event_stream": "same hand-authored synthetic user-report event per case",
            "shared_response_cutoff": "production absolute response deadline relative to departure, or common-prefix fallback cutoff",
            "query_cost_and_latency": "unmodeled",
            "efficiency_comparison": "not fair; no policy superiority claim is supported",
            "adopted_event_baseline": "separate evidence availability; behavior reference only",
        },
        "input_fingerprints": {
            "scenario_file": {
                "path": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(DATA_PATH),
            },
            "replay_script": {
                "path": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "production_scheduler": {
                "path": str(SCHEDULER_PATH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256(SCHEDULER_PATH),
            },
        },
        "policies": policies,
        "scope_limit": (
            "The replay calls the production deterministic scheduler but uses hand-authored "
            "route profiles and event clocks. It does not estimate probabilities, source "
            "independence, provider latency, user behavior, or field truth. The event-driven "
            "baseline and manual-query policies share one synthetic observation stream, but "
            "query cost and latency are unmodeled; their results are not a fair efficiency "
            "comparison and support no superiority claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows = run(data)
    summaries = summarize(rows, data["cases"])

    sensitivity = {}
    for threshold in (0, 60, 100, 150, 250):
        threshold_rows = run(data, distance_threshold_override=threshold)
        scheduled = [row for row in threshold_rows
                     if row["policy"] == "production_scheduler"]
        sensitivity[str(threshold)] = {
            "distance_threshold_m": threshold,
            "cases_with_query_attempt": sum(row["query_attempts"] for row in scheduled),
            "schedule_status_counts": {
                status: sum(row["schedule_status"] == status for row in scheduled)
                for status in sorted({row["schedule_status"] for row in scheduled})
            },
        }
    summaries["distance_threshold_sensitivity"] = sensitivity

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "paired_rows.csv"
    json_path = args.output_dir / "summary.json"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
