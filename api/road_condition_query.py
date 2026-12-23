"""Prepare public and administrator road-condition API response data."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RoadConditionQueryDependencies:
    list_conditions: Callable[..., list[dict[str, Any]]]
    purge_revoked_conditions: Callable[[], Any]
    condition_labels: dict[str, str]
    current_condition_version: Callable[[list[dict[str, Any]]], str]
    current_data_version: Callable[[], str]
    fetch_live_traffic: Callable[[], dict[str, Any]]
    match_traffic_roads: Callable[..., dict[str, Any]]
    traffic_condition_version: Callable[[list[dict[str, Any]]], str]
    get_network: Callable[[], Any]
    load_network: Callable[[], Any]
    get_routing_index: Callable[[Any], Any]
    log_mapping_warning: Callable[[str], Any]


def build_road_condition_response_data(
    *,
    include_all: bool,
    is_admin: bool,
    version_only: bool,
    include_route_data_version: bool,
    include_live_traffic: bool,
    dependencies: RoadConditionQueryDependencies,
) -> dict[str, Any]:
    """Query effective conditions and shape the existing API response data."""
    if include_all and is_admin:
        dependencies.purge_revoked_conditions()

    conditions = dependencies.list_conditions(
        include_inactive=include_all and is_admin,
        strict=True,
    )
    active_conditions = (
        dependencies.list_conditions(strict=True)
        if include_all and is_admin else conditions
    )
    active_event_version = dependencies.current_condition_version(active_conditions)
    now = time.time()
    for condition in conditions:
        condition["type_label"] = dependencies.condition_labels.get(
            condition["type"], condition["type"],
        )
        if include_all and is_admin:
            start = condition.get("start_time", 0) or 0
            end = condition.get("end_time", 0) or 0
            if condition.get("revoked_at"):
                condition["status"] = "revoked"
            elif end and now > end:
                condition["status"] = "expired"
            elif start and now < start:
                condition["status"] = "scheduled"
            else:
                condition["status"] = "active"
            due = condition.get("review_due_at")
            if condition["status"] in {"revoked", "expired"}:
                condition["review_status"] = "not_required"
            elif due is None:
                condition["review_status"] = "unscheduled"
            elif float(due) <= now:
                condition["review_status"] = "overdue"
            else:
                condition["review_status"] = "scheduled"
        else:
            condition.pop("audit", None)
            condition.pop("source", None)
            condition.pop("review_due_at", None)
            condition.pop("last_reviewed_at", None)
            condition.pop("last_review_note", None)

    if version_only:
        version: dict[str, Any] = {"active_event_version": active_event_version}
        if include_route_data_version:
            version["data_version"] = dependencies.current_data_version()
        if include_live_traffic:
            snapshot = dependencies.fetch_live_traffic()
            traffic_status = snapshot.get("status", "unavailable")
            version["live_traffic_status"] = traffic_status
            if snapshot.get("freshness") == "fresh" and traffic_status == "ok":
                try:
                    graph = dependencies.get_network()
                    if graph is None:
                        graph = dependencies.load_network()
                    drive_graph = dependencies.get_routing_index(graph).for_mode("drive").graph
                    matched = dependencies.match_traffic_roads(
                        drive_graph,
                        snapshot.get("roads") or [],
                        fetched_at_epoch=snapshot.get("fetched_at_epoch"),
                        freshness=snapshot.get("freshness"),
                    )
                    version["live_traffic_version"] = dependencies.traffic_condition_version(
                        matched.get("conditions") or [],
                    )
                    if snapshot.get("fetched_at"):
                        version["live_traffic_fetched_at"] = snapshot["fetched_at"]
                except Exception as error:
                    dependencies.log_mapping_warning(type(error).__name__)
                    version["live_traffic_status"] = "mapping_unavailable"
        return version

    return {
        "conditions": conditions,
        "count": len(conditions),
        "active_event_version": active_event_version,
    }
