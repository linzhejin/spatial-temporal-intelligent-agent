"""Paired diagnostic: frozen v1 threshold baseline vs production v2 rule."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.conditional_execution import synthesize_policy  # noqa: E402

DATA_PATH = Path(__file__).with_name("scenarios.json")
SCHEDULER_PATH = ROOT / "agents" / "conditional_execution.py"
V1_SUMMARY_PATH = ROOT / "experiments" / "conditional_policy_replay_v1" / "summary.json"
SCRIPT_PATH = Path(__file__)
OUTCOMES = ("verified_open", "verified_closed", "unknown")
UNCERTAIN_EDGE = (2, 3, 0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def route(profile: dict, strategy: str) -> dict:
    distance = profile.get("distance_m")
    return {
        "mode": "walk",
        "duration_min": profile.get("duration_min"),
        "distance_m": distance,
        "recommended_length_m": distance,
        "recommended_edge_ids": profile["edges"],
        "route_state": {
            "start": {"name": "A"}, "end": {"name": "B"},
            "strategy": {"name": strategy},
        },
        "route_verification": {"status": "pass"},
    }


def prepared(strategy: str) -> list[tuple[str, str, dict]]:
    base = {"start": {"name": "A"}, "end": {"name": "B"},
            "mode": "walk", "strategy": strategy, "departure_time": None}
    return [
        ("open", "verified_open", {**base, "constraints": {"excluded_edge_ids": []}}),
        ("closed", "verified_closed", {
            **base, "constraints": {"excluded_edge_ids": [list(UNCERTAIN_EDGE)]},
        }),
        ("fallback", "unknown", {
            **base, "constraints": {"excluded_edge_ids": [list(UNCERTAIN_EDGE)]},
        }),
    ]


def old_threshold_status(case: dict) -> tuple[str, str, float | None]:
    """Frozen copy of v1's route-threshold decision, not the production rule."""
    if case.get("blocked_upstream"):
        return case["blocked_upstream"], "upstream_case_failure", None
    open_case, fallback_case = case["open"], case["fallback"]
    closed_case = case.get("closed", fallback_case)
    same_route = open_case["edges"] == closed_case["edges"]
    try:
        open_eta = float(open_case["duration_min"]) * 60
        fallback_eta = float(fallback_case["duration_min"]) * 60
        open_dist = float(open_case["distance_m"])
        fallback_dist = float(fallback_case["distance_m"])
        values_ok = all(
            value >= 0 and value == value and abs(value) != float("inf")
            for value in (open_eta, fallback_eta, open_dist, fallback_dist)
        )
    except (TypeError, ValueError):
        values_ok = False
        open_eta = fallback_eta = open_dist = fallback_dist = None
    eta_gap = fallback_eta - open_eta if values_ok else None
    distance_gap = fallback_dist - open_dist if values_ok else None
    edge_changes = (UNCERTAIN_EDGE in map(tuple, open_case["edges"])) != (
        UNCERTAIN_EDGE in map(tuple, closed_case["edges"])
    )
    same_objective = case.get("strategy") == "shortest"
    material = bool(
        values_ok and same_objective and (
            (distance_gap >= 100 and eta_gap >= -60)
            or (eta_gap >= 60 and distance_gap >= -100)
        )
    )
    no_benefit = bool(values_ok and same_objective and (
        (distance_gap <= 0 and eta_gap <= 0)
        or (0 <= distance_gap < 100 and 0 <= eta_gap < 60)
    ))
    decision_sensitive = material if values_ok and same_objective else edge_changes
    manual_optional = not same_route and not material and not no_benefit
    if same_route or (not decision_sensitive and not manual_optional):
        return "not_needed", "legacy_same_or_below_threshold", distance_gap
    if float(case["prefix_duration_s"]) <= 0:
        return "predeparture_only", "legacy_no_shared_prefix_window", distance_gap
    if manual_optional:
        return "manual_optional", "legacy_unsupported_cost_basis", distance_gap
    return "scheduled", "legacy_60s_100m_threshold", distance_gap


def production_status(case: dict) -> tuple[str, str, float | None]:
    if case.get("blocked_upstream"):
        return case["blocked_upstream"], "upstream_case_failure", None
    outcome_routes = [
        {"label": "open", "route": route(case["open"], case["strategy"])},
        {"label": "closed", "route": route(
            case.get("closed", case["fallback"]), case["strategy"],
        )},
        {"label": "fallback", "route": route(case["fallback"], case["strategy"])},
    ]
    departure = 1000.0
    policy = synthesize_policy(
        question="synthetic road state",
        prepared=prepared(case["strategy"]),
        evaluated=outcome_routes,
        fallback_label="fallback",
        departure_epoch=departure,
        deadline_epoch=departure + 3600,
        prefix_duration_s={
            outcome: float(case["prefix_duration_s"])
            for outcome in ("open", "closed", "fallback")
        },
        prefix_distance_m=float(case["prefix_distance_m"]),
        verification_budget=1,
    )
    schedule = policy["verification_schedule"]
    return schedule["status"], schedule["reason"], schedule["route_cost_comparison"].get(
        "worst_case_fallback_gap_m"
    )


def resolved_action(case: dict, *, offered: bool, cutoff_s: float) -> tuple[str, int]:
    event = case.get("information_event") or {}
    attempted = int(offered)
    if (not offered or event.get("outcome") not in OUTCOMES[:2]
            or event.get("at_s") is None or not event.get("location_reliable")
            or not event.get("route_version_unchanged")
            or float(event["at_s"]) > cutoff_s):
        return "fallback", attempted
    if event["outcome"] == "verified_open":
        return "open", attempted
    return ("closed" if case.get("closed") else "fallback"), attempted


def run(data: dict) -> tuple[list[dict], dict]:
    rows = []
    for case in data["cases"]:
        old_status, old_reason, old_gap = old_threshold_status(case)
        new_status, new_reason, new_gap = production_status(case)
        cutoff_s = max(0.0, float(case.get("prefix_duration_s", 0.0)))
        for policy_name, status, reason, gap in (
            ("legacy_threshold_v1", old_status, old_reason, old_gap),
            ("finite_scenario_worst_case_fallback_gap_v2", new_status, new_reason, new_gap),
        ):
            offered = status in {"scheduled", "manual_optional", "predeparture_only"}
            choice, attempts = resolved_action(case, offered=offered, cutoff_s=cutoff_s)
            event = case.get("information_event") or {}
            rows.append({
                "case_id": case["id"],
                "policy": policy_name,
                "schedule_status": status,
                "reason_code": reason,
                "query_offered": offered,
                "query_attempts": attempts,
                "worst_case_fallback_gap_m": gap,
                "shared_prefix_cutoff_s": cutoff_s,
                "reported_outcome": event.get("outcome"),
                "information_arrival_s": event.get("at_s"),
                "location_reliable": event.get("location_reliable"),
                "route_version_unchanged": event.get("route_version_unchanged"),
                "route_choice": choice,
                "truth_at_fork": case["truth_at_fork"],
                "unsafe_open": choice == "open" and case["truth_at_fork"] == "verified_closed",
                "fallback_when_truth_open": choice == "fallback" and case["truth_at_fork"] == "verified_open",
                "upstream_failure": case.get("blocked_upstream"),
                "input_json": json.dumps(case, ensure_ascii=False, sort_keys=True,
                                          separators=(",", ":")),
            })
    paired = {}
    for row in rows:
        paired.setdefault(row["case_id"], {})[row["policy"]] = row
    pair_changes = sum(
        pair["legacy_threshold_v1"]["query_offered"]
        != pair["finite_scenario_worst_case_fallback_gap_v2"]["query_offered"]
        for pair in paired.values()
    )
    result = {
        "version": "conditional-policy-replay-v2",
        "evidence_class": "paired synthetic diagnostic only; no supplier or field records",
        "rule_name": "finite_scenario_worst_case_fallback_gap_v2",
        "legacy_baseline": "frozen 60-second and 100-metre v1 threshold rule",
        "case_denominator": len(data["cases"]),
        "policy_rows_including_upstream_failures": len(rows),
        "paired_cases_with_query_offer_change": pair_changes,
        "input_sample_relation": (
            "contains all 15 v1 case IDs and original case values unchanged, plus 2 "
            "predeclared v2-only edge cases"
        ),
        "v1_cases_preserved": 15,
        "v2_only_cases": [
            "v2_small_positive_gap_below_legacy_threshold",
            "v2_closed_only_branch_has_lower_distance",
        ],
        "common_modeled_information": "same hand-authored event, cutoff, location reliability, route version, and truth fields per paired case",
        "query_cost_latency_reliability": "unmodeled; no efficiency or superiority claim",
        "outcomes": {},
        "input_fingerprints": {
            "v2_scenario_file": {"path": DATA_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(DATA_PATH)},
            "v1_scenario_file": {
                "path": "experiments/conditional_policy_replay_v1/scenarios.json",
                "sha256": sha256(ROOT / "experiments" / "conditional_policy_replay_v1" / "scenarios.json"),
            },
            "runner": {"path": SCRIPT_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(SCRIPT_PATH)},
            "production_scheduler": {
                "path": SCHEDULER_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(SCHEDULER_PATH),
            },
        },
        "limits": [
            "The v1 data contains hand-authored route profiles and one synthetic event per case.",
            "This replay calls production synthesize_policy for v2, but route generation, movement, user response, and event truth remain abstractions.",
            "The old baseline is a frozen local copy of the prior threshold decision, not a separately deployed historical binary.",
            "A positive worst-case fallback gap is a scheduling trigger only; it is not expected value, classical minmax regret optimization, or query value after costs.",
        ],
    }
    for name in ("legacy_threshold_v1", "finite_scenario_worst_case_fallback_gap_v2"):
        subset = [row for row in rows if row["policy"] == name]
        result["outcomes"][name] = {
            "denominator_cases": len(subset),
            "query_offered": sum(row["query_offered"] for row in subset),
            "query_attempts": sum(row["query_attempts"] for row in subset),
            "unsafe_open_routes": sum(row["unsafe_open"] for row in subset),
            "fallback_when_truth_open": sum(row["fallback_when_truth_open"] for row in subset),
            "upstream_failure_rows": sum(bool(row["upstream_failure"]) for row in subset),
            "schedule_status_counts": {
                status: sum(row["schedule_status"] == status for row in subset)
                for status in sorted({row["schedule_status"] for row in subset})
            },
        }
    v1_case_ids = {case["id"] for case in data["cases"][:15]}
    legacy_v1_rows = [
        row for row in rows
        if row["policy"] == "legacy_threshold_v1" and row["case_id"] in v1_case_ids
    ]
    legacy_status_counts = {
        status: sum(row["schedule_status"] == status for row in legacy_v1_rows)
        for status in sorted({row["schedule_status"] for row in legacy_v1_rows})
    }
    historical_v1 = json.loads(V1_SUMMARY_PATH.read_text(encoding="utf-8"))
    historical_counts = historical_v1["policies"]["production_scheduler"][
        "schedule_status_counts"
    ]
    result["archived_v1_rule_baseline_check"] = {
        "summary_sha256": sha256(V1_SUMMARY_PATH),
        "case_count": len(legacy_v1_rows),
        "query_attempts": sum(row["query_attempts"] for row in legacy_v1_rows),
        "status_counts": legacy_status_counts,
        "matches_archived_v1_production_scheduler": legacy_status_counts == historical_counts,
    }
    return rows, result


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rows, summary = run(data)
    csv_path = Path(__file__).with_name("paired_rows.csv")
    summary_path = Path(__file__).with_name("summary.json")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps({"cases": summary["case_denominator"],
                      "rows": summary["policy_rows_including_upstream_failures"],
                      "paired_query_offer_changes": summary["paired_cases_with_query_offer_change"],
                      "sha256": summary["input_fingerprints"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
