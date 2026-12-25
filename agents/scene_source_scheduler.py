"""Deterministic selection of a route-relevant source query.

The scheduler ranks only facts a source can supply and its declared hard
latency bound. It does not turn source labels or trust tiers into probabilities
and does not infer independence from different source IDs.
"""

from __future__ import annotations

import math


_RANKING_RULE = "new_facts_desc_then_latency_asc_then_source_id"
_FACT_REQUESTS = {
    "source_material": "通知原文、公开链接或现场描述",
    "road_binding": "道路名、路口或准确位置",
    "event_state": "现场或通知明确写出的道路状态",
    "validity": "观察时间或通知有效时段",
    "direction": "受影响方向",
    "affected_mode": "受影响的步行、骑行或驾车方式",
    "additional_source_material": "另一份来源材料（如有）",
}


def _string_set(value, field: str) -> set[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise ValueError(f"{field} must be a collection of strings")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must contain non-empty strings")
    return {item.strip() for item in value}


def _manual_input_options(candidates, missing: set[str]) -> list[dict]:
    """Expose user-actionable evidence intake without treating it as verified."""
    if not isinstance(candidates, (list, tuple)):
        return []
    options = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        manual = candidate.get("manual_input")
        if not isinstance(manual, dict) or manual.get("audience") != "user":
            continue
        source_id = candidate.get("source_id")
        tool = manual.get("tool")
        prompt = manual.get("prompt")
        route_effect = manual.get("route_effect")
        if not all(isinstance(value, str) and value.strip()
                   for value in (source_id, tool, prompt, route_effect)):
            continue
        try:
            covers = _string_set(candidate.get("capabilities", []), "capabilities") & missing
        except ValueError:
            continue
        if not covers:
            continue
        option = {
            "source_id": source_id.strip(),
            "requested_facts": sorted(covers),
            "requested_information": [
                _FACT_REQUESTS[fact] for fact in sorted(covers)
                if fact in _FACT_REQUESTS
            ],
            "tool": tool.strip(),
            "prompt": prompt.strip(),
            "route_effect": route_effect.strip(),
        }
        submitted_source = manual.get("source")
        if isinstance(submitted_source, str) and submitted_source.strip():
            option["source"] = submitted_source.strip()
        options.append(option)
    return sorted(options, key=lambda item: item["source_id"])


def choose_next_source(
    *,
    required_facts,
    known_facts,
    candidates,
    mode: str,
    remaining_time_s: float,
    remaining_queries: int,
    attempted_lineage_ids=(),
) -> dict:
    """Choose one query that can add route-relevant facts before the deadline.

    Candidate fields are ``source_id``, ``capabilities``, ``max_latency_s``
    and optional ``available``, ``modes``, ``lineage_id`` and
    ``independence_status``. ``max_latency_s`` must be a conservative bound
    supplied by the adapter, not an average or an invented estimate.
    """
    required = _string_set(required_facts, "required_facts")
    known = _string_set(known_facts, "known_facts")
    attempted = _string_set(attempted_lineage_ids, "attempted_lineage_ids")
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("mode must be a non-empty string")
    if isinstance(remaining_queries, bool) or not isinstance(remaining_queries, int):
        raise ValueError("remaining_queries must be an integer")
    if remaining_queries < 0:
        raise ValueError("remaining_queries cannot be negative")
    if isinstance(remaining_time_s, bool):
        raise ValueError("remaining_time_s must be finite and non-negative")
    try:
        remaining_time = float(remaining_time_s)
    except (TypeError, ValueError):
        raise ValueError("remaining_time_s must be finite and non-negative") from None
    if not math.isfinite(remaining_time) or remaining_time < 0:
        raise ValueError("remaining_time_s must be finite and non-negative")

    missing = required - known
    if not missing:
        return {"status": "not_needed", "reason": "required_facts_already_known"}
    if remaining_queries == 0:
        return {
            "status": "budget_exhausted", "reason": "query_budget_exhausted",
            "missing_facts": sorted(missing),
            "manual_input_options": _manual_input_options(candidates, missing),
        }
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("candidates must be a list or tuple")

    eligible = []
    excluded = []

    def exclude(source_id, reason, detail=None):
        item = {"source_id": source_id, "reason": reason}
        if isinstance(detail, str) and detail.strip():
            item["detail"] = detail.strip()
        excluded.append(item)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        source_id = candidate.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            continue
        source_id = source_id.strip()
        if candidate.get("available", True) is not True:
            exclude(source_id, "source_unavailable", candidate.get("unavailable_reason"))
            continue
        modes = candidate.get("modes")
        if modes is not None and mode not in _string_set(modes, "modes"):
            exclude(source_id, "mode_not_supported")
            continue
        lineage_id = candidate.get("lineage_id")
        if isinstance(lineage_id, str) and lineage_id in attempted:
            exclude(source_id, "source_lineage_already_attempted")
            continue
        try:
            latency = float(candidate.get("max_latency_s"))
        except (TypeError, ValueError):
            exclude(source_id, "latency_bound_missing_or_invalid")
            continue
        if (isinstance(candidate.get("max_latency_s"), bool)
                or not math.isfinite(latency) or latency < 0):
            exclude(source_id, "latency_bound_missing_or_invalid")
            continue
        if latency > remaining_time:
            exclude(source_id, "latency_exceeds_remaining_time")
            continue
        capabilities = _string_set(candidate.get("capabilities", []), "capabilities")
        covers = capabilities & missing
        if not covers:
            exclude(source_id, "no_missing_required_fact_covered")
            continue
        independence = candidate.get("independence_status", "unknown")
        if independence not in {"unknown", "independent_verified", "known_same_source",
                                "derived_or_reposted"}:
            independence = "unknown"
        eligible.append((
            -len(covers), latency, source_id.strip(), sorted(covers),
            lineage_id if isinstance(lineage_id, str) else None, independence,
        ))

    if not eligible:
        return {
            "status": "no_eligible_source",
            "reason": "no_available_source_covers_missing_facts_before_deadline",
            "missing_facts": sorted(missing),
            "manual_input_options": _manual_input_options(candidates, missing),
            "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
        }
    chosen = min(eligible)
    _, latency, source_id, covers, lineage_id, independence = chosen
    excluded.extend(
        {"source_id": item[2], "reason": "ranked_below_selected_source",
         "selected_source_id": source_id}
        for item in eligible if item[2] != source_id
    )
    return {
        "status": "scheduled",
        "source_id": source_id,
        "covers": covers,
        "remaining_facts": sorted(missing - set(covers)),
        "max_latency_s": latency,
        "lineage_id": lineage_id,
        "independence_status": independence,
        "ranking_rule": _RANKING_RULE,
        "probability_model_used": False,
        "excluded_candidates": sorted(excluded, key=lambda item: item["source_id"]),
    }
