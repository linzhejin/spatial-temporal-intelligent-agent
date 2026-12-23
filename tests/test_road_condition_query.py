from __future__ import annotations

from types import SimpleNamespace

import pytest

from api import road_condition_query


class _Unavailable(Exception):
    pass


def _dependencies(conditions, **overrides):
    values = {
        "list_conditions": lambda **_kwargs: conditions,
        "purge_revoked_conditions": lambda: None,
        "condition_labels": {"closure": "封闭"},
        "current_condition_version": lambda events: f"version-{len(events)}",
        "current_data_version": lambda: "graph-v1",
        "fetch_live_traffic": lambda: {"status": "unavailable"},
        "match_traffic_roads": lambda *_args, **_kwargs: {"conditions": []},
        "traffic_condition_version": lambda events: f"traffic-{len(events)}",
        "get_network": lambda: object(),
        "load_network": lambda: object(),
        "get_routing_index": lambda _graph: SimpleNamespace(
            for_mode=lambda _mode: SimpleNamespace(graph="drive-graph"),
        ),
        "log_mapping_warning": lambda _name: None,
    }
    values.update(overrides)
    return road_condition_query.RoadConditionQueryDependencies(**values)


def _query(dependencies, **overrides):
    values = {
        "include_all": False,
        "is_admin": False,
        "version_only": False,
        "include_route_data_version": False,
        "include_live_traffic": False,
        "dependencies": dependencies,
    }
    values.update(overrides)
    return road_condition_query.build_road_condition_response_data(**values)


def test_public_query_hides_admin_fields_and_versions_original_snapshot():
    event = {
        "type": "closure",
        "audit": [{"action": "created"}],
        "source": {"kind": "manager_record"},
        "review_due_at": 20,
        "last_reviewed_at": 15,
        "last_review_note": "reviewed",
    }
    response = _query(_dependencies([event]))

    assert response["count"] == 1
    assert response["active_event_version"] == "version-1"
    assert response["conditions"] == [{"type": "closure", "type_label": "封闭"}]


def test_admin_all_query_purges_and_adds_event_and_review_status(monkeypatch):
    monkeypatch.setattr(road_condition_query.time, "time", lambda: 100)
    event = {
        "type": "closure",
        "start_time": 200,
        "review_due_at": 150,
        "audit": [],
    }
    calls = {"purge": 0, "list": []}

    def list_conditions(**kwargs):
        calls["list"].append(kwargs)
        return [event]

    def purge():
        calls["purge"] += 1

    response = _query(
        _dependencies([event], list_conditions=list_conditions, purge_revoked_conditions=purge),
        include_all=True,
        is_admin=True,
    )

    assert calls["purge"] == 1
    assert calls["list"] == [{"include_inactive": True, "strict": True}, {"strict": True}]
    assert response["conditions"][0]["status"] == "scheduled"
    assert response["conditions"][0]["review_status"] == "scheduled"


def test_version_query_includes_traffic_version_after_matching_fresh_snapshot():
    seen = {}
    traffic = {
        "status": "ok",
        "freshness": "fresh",
        "roads": [{"id": "road-1"}],
        "fetched_at_epoch": 90,
        "fetched_at": "2026-12-22T10:00:00Z",
    }

    def match(graph, roads, **kwargs):
        seen.update(graph=graph, roads=roads, **kwargs)
        return {"conditions": [{"edge_id": "edge-1"}]}

    response = _query(
        _dependencies([], fetch_live_traffic=lambda: traffic, match_traffic_roads=match),
        version_only=True,
        include_route_data_version=True,
        include_live_traffic=True,
    )

    assert response["active_event_version"] == "version-0"
    assert response["data_version"] == "graph-v1"
    assert response["live_traffic_status"] == "ok"
    assert response["live_traffic_version"] == "traffic-1"
    assert response["live_traffic_fetched_at"] == traffic["fetched_at"]
    assert seen == {
        "graph": "drive-graph",
        "roads": traffic["roads"],
        "fetched_at_epoch": 90,
        "freshness": "fresh",
    }


def test_version_query_reports_mapping_unavailable_without_failing_request():
    warnings = []
    traffic = {"status": "ok", "freshness": "fresh", "roads": []}

    def fail_mapping(*_args, **_kwargs):
        raise RuntimeError("map unavailable")

    response = _query(
        _dependencies(
            [],
            fetch_live_traffic=lambda: traffic,
            match_traffic_roads=fail_mapping,
            log_mapping_warning=warnings.append,
        ),
        version_only=True,
        include_live_traffic=True,
    )

    assert response["live_traffic_status"] == "mapping_unavailable"
    assert "live_traffic_version" not in response
    assert warnings == ["RuntimeError"]


def test_condition_store_unavailable_is_propagated_for_http_mapping():
    def unavailable(**_kwargs):
        raise _Unavailable

    with pytest.raises(_Unavailable):
        _query(_dependencies([], list_conditions=unavailable))
