"""Cross-check event-level metrics against reviewed sample evidence."""
from __future__ import annotations

import math
from dataclasses import dataclass

from vision.readiness_validation import _count, _metric, _valid_cluster_interval
from vision.specialized_evaluation import summarize_binary_counts


@dataclass(frozen=True, slots=True)
class CampusEventMetrics:
    counts: dict | None
    targets: dict | None
    intervals_ready: bool
    sample_details_ready: bool
    issues: tuple[str, ...]


def audit_campus_event_metrics(
    event_report_value: dict | None,
    event_validated: dict | None,
    event_kinds: list[str],
    event_kind_test_groups: dict[str, set[str]],
    event_kind_positive_groups: dict[str, set[str]],
) -> CampusEventMetrics:
    """Validate event aggregates, per-sample evidence, targets, and intervals."""
    issues: list[str] = []
    event_counts = None
    event_targets = None
    event_intervals_ready = False
    event_sample_details_ready = False
    if event_report_value:
        metrics = event_report_value.get("event_metrics")
        by_kind = metrics.get("by_kind") if isinstance(metrics, dict) else None
        if isinstance(by_kind, dict):
            if set(by_kind) != set(event_kinds):
                issues.append("event report event-kind metrics do not match manifest")
            event_counts = {
                kind: {
                    "tp": _count(row.get("counts"), "tp"),
                    "fp": _count(row.get("counts"), "fp"),
                    "fn": _count(row.get("counts"), "fn"),
                }
                for kind, row in by_kind.items() if isinstance(row, dict)
            }
            for kind, counts in event_counts.items():
                if any(value is None for value in counts.values()):
                    issues.append(f"report has invalid {kind} event counts")

            event_metrics = metrics if isinstance(metrics, dict) else {}
            expected_samples = {sample["sample_id"]: sample for sample in event_validated["samples"]} \
                if event_validated else {}
            sample_details = event_metrics.get("samples")
            if (not isinstance(sample_details, dict)
                    or set(sample_details) != set(expected_samples)):
                issues.append("event report missing per-sample miss details")
            else:
                event_sample_details_ready = True
                sample_kind_totals = {
                    kind: {"tp": 0, "fp": 0, "fn": 0} for kind in event_kinds
                }
                for sample_id, sample in expected_samples.items():
                    detail = sample_details.get(sample_id)
                    counts = detail.get("counts") if isinstance(detail, dict) else None
                    counts_by_kind = detail.get("counts_by_kind") if isinstance(detail, dict) else None
                    matched = detail.get("matches") if isinstance(detail, dict) else None
                    missed = detail.get("unmatched_event_ids") if isinstance(detail, dict) else None
                    extra = detail.get("unmatched_candidate_ids") if isinstance(detail, dict) else None
                    actual_by_id = {event["event_id"]: event["kind"] for event in sample["events"]}
                    actual_ids = set(actual_by_id)
                    tp, fp, fn = (_count(counts, key) for key in ("tp", "fp", "fn"))
                    matched_event_ids = [item.get("event_id") for item in matched
                                         if isinstance(item, dict)] if isinstance(matched, list) else []
                    matched_candidate_ids = [item.get("candidate_id") for item in matched
                                             if isinstance(item, dict)] if isinstance(matched, list) else []
                    if (not isinstance(detail, dict)
                            or detail.get("group_id") != sample["group_id"]
                            or not isinstance(matched, list)
                            or not isinstance(missed, list)
                            or not isinstance(extra, list)
                            or any(not isinstance(item, str) or not item for item in missed + extra)
                            or any(not isinstance(item, dict)
                                   or not isinstance(item.get("event_id"), str)
                                   or not item.get("event_id")
                                   or not isinstance(item.get("candidate_id"), str)
                                   or not item.get("candidate_id")
                                   or item.get("kind") not in sample["event_kinds"]
                                   or actual_by_id.get(item.get("event_id")) != item.get("kind")
                                   for item in matched)
                            or len(set(matched_event_ids)) != len(matched_event_ids)
                            or len(set(matched_candidate_ids)) != len(matched_candidate_ids)
                            or len(set(extra)) != len(extra)
                            or set(matched_event_ids) & set(missed)
                            or set(matched_event_ids) | set(missed) != actual_ids
                            or not set(missed).issubset(actual_ids)
                            or len(set(missed)) != len(missed)
                            or set(matched_candidate_ids) & set(extra)
                            or tp != len(matched) or fp != len(extra) or fn != len(missed)
                            or tp + fn != len(actual_ids)
                            or detail.get("ground_truth_event_count") != len(actual_ids)
                            or detail.get("candidate_count") != tp + fp):
                        event_sample_details_ready = False
                        issues.append(f"event report has invalid per-sample miss details: {sample_id}")
                        continue

                    expected_kinds = set(sample["event_kinds"])
                    if not isinstance(counts_by_kind, dict) or set(counts_by_kind) != expected_kinds:
                        event_sample_details_ready = False
                        issues.append(f"event report has invalid per-sample kind counts: {sample_id}")
                        continue
                    matched_by_kind = {kind: 0 for kind in expected_kinds}
                    missed_by_kind = {kind: 0 for kind in expected_kinds}
                    for item in matched:
                        matched_by_kind[item["kind"]] += 1
                    for event_id in missed:
                        missed_by_kind[actual_by_id[event_id]] += 1
                    parsed_kind_counts = {}
                    for kind in expected_kinds:
                        kind_counts = {
                            key: _count(counts_by_kind.get(kind), key)
                            for key in ("tp", "fp", "fn")
                        }
                        if (any(value is None for value in kind_counts.values())
                                or kind_counts["tp"] != matched_by_kind[kind]
                                or kind_counts["fn"] != missed_by_kind[kind]):
                            event_sample_details_ready = False
                            issues.append(
                                f"event report has inconsistent per-sample kind counts: {sample_id}.{kind}"
                            )
                            break
                        parsed_kind_counts[kind] = kind_counts
                    if not event_sample_details_ready:
                        continue
                    if any(sum(row[key] for row in parsed_kind_counts.values()) != value
                           for key, value in (("tp", tp), ("fp", fp), ("fn", fn))):
                        event_sample_details_ready = False
                        issues.append(
                            f"event report kind counts do not sum to per-sample counts: {sample_id}"
                        )
                        continue
                    for kind, kind_counts in parsed_kind_counts.items():
                        for key, value in kind_counts.items():
                            sample_kind_totals[kind][key] += value

                if event_sample_details_ready:
                    for kind in event_kinds:
                        if sample_kind_totals.get(kind) != (event_counts or {}).get(kind):
                            event_sample_details_ready = False
                            issues.append(
                                f"event report aggregate counts do not match per-sample details: {kind}"
                            )

            interval_checks = {}
            for kind in event_kinds:
                row = by_kind.get(kind)
                expected_groups = len(event_kind_test_groups.get(kind, set()))
                if not isinstance(row, dict):
                    interval_checks[kind] = False
                    continue
                reported_group_count = row.get("flight_group_count")
                if reported_group_count != expected_groups:
                    issues.append(f"event report flight_group_count mismatch: {kind}")
                ci_by_metric = row.get("flight_cluster_bootstrap_95_ci")
                intervals_valid = isinstance(ci_by_metric, dict)
                if not intervals_valid:
                    issues.append(f"event report missing confidence interval: {kind}")
                else:
                    for metric_name in ("precision", "recall", "f1"):
                        if metric_name not in ci_by_metric:
                            intervals_valid = False
                            issues.append(
                                f"event report missing confidence interval: {kind}.{metric_name}"
                            )
                            continue
                        interval = ci_by_metric[metric_name]
                        if expected_groups < 2:
                            if interval is not None:
                                intervals_valid = False
                                issues.append(
                                    f"event report has invalid confidence interval: {kind}.{metric_name}"
                                )
                        elif not _valid_cluster_interval(
                                interval, expected_group_count=expected_groups):
                            intervals_valid = False
                            issues.append(
                                f"event report has invalid confidence interval: {kind}.{metric_name}"
                            )
                interval_checks[kind] = intervals_valid
                counts = event_counts.get(kind, {}) if event_counts else {}
                if all(counts.get(key) is not None for key in ("tp", "fp", "fn")):
                    expected_metrics = summarize_binary_counts(**counts)
                    reported_metrics = row.get("metrics") if isinstance(row, dict) else None
                    if (not isinstance(reported_metrics, dict)
                            or any(_metric(reported_metrics, metric) is None
                                   or not math.isclose(
                                       _metric(reported_metrics, metric), expected_metrics[metric],
                                       rel_tol=0, abs_tol=1e-6,
                                   ) for metric in ("precision", "recall", "f1"))):
                        issues.append(f"event report metrics do not match counts: {kind}")
                truth_count = sum(
                    1 for sample in expected_samples.values()
                    for event in sample["events"] if event["kind"] == kind
                )
                if (counts.get("tp") is not None and counts.get("fn") is not None
                        and counts["tp"] + counts["fn"] != truth_count):
                    issues.append(f"event report ground-truth count mismatch: {kind}")

            event_targets = {
                kind: {
                    "precision": _metric(row.get("metrics"), "precision")
                    if isinstance(row, dict) else None,
                    "recall": _metric(row.get("metrics"), "recall")
                    if isinstance(row, dict) else None,
                    "precision_target": 0.90,
                    "recall_target": 0.80,
                    "test_flight_count": len(event_kind_test_groups.get(kind, set())),
                    "positive_test_flight_count": len(event_kind_positive_groups.get(kind, set())),
                    "false_positive_count": event_counts.get(kind, {}).get("fp"),
                    "flight_coverage_met": len(event_kind_test_groups.get(kind, set())) >= 3,
                    "met": bool(
                        isinstance(row, dict)
                        and _metric(row.get("metrics"), "precision") is not None
                        and _metric(row.get("metrics"), "recall") is not None
                        and _metric(row.get("metrics"), "precision") >= 0.90
                        and _metric(row.get("metrics"), "recall") >= 0.80
                    ),
                }
                for kind, row in by_kind.items()
            }
            event_intervals_ready = bool(interval_checks) and all(interval_checks.values())
        elif event_report_value:
            issues.append("event report missing event-kind metrics")
    return CampusEventMetrics(
        counts=event_counts,
        targets=event_targets,
        intervals_ready=event_intervals_ready,
        sample_details_ready=event_sample_details_ready,
        issues=tuple(issues),
    )
