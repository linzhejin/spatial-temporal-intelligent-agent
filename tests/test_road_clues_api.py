"""HTTP integration for clue collection, review, adoption and event linkage."""
from __future__ import annotations

import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from spatial import road_clues
from spatial import road_conditions as rc
from spatial.coord_transform import wgs84_to_gcj02
from tests.real_resources import model_resource, validation_resource

HEADERS = {"X-Admin-Token": "test-token-xyz"}


def _haversine_m(lng1, lat1, lng2, lat2):
    radius = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def _make_graph():
    graph = nx.MultiDiGraph()
    points = {
        0: (114.36000, 30.53000), 1: (114.36042, 30.53000),
        2: (114.36125, 30.53000), 3: (114.36167, 30.53000),
        4: (114.36000, 30.53040), 5: (114.36042, 30.53040),
        6: (114.36125, 30.53040), 7: (114.36167, 30.53040),
        8: (114.36042, 30.52991), 9: (114.36125, 30.52991),
    }
    for node, (x, y) in points.items():
        graph.add_node(node, x=x, y=y)
    edges = [
        (0, 1, "自强大道"), (1, 2, "自强大道"), (2, 3, "自强大道"),
        (4, 5, "北环路"), (5, 6, "北环路"), (6, 7, "北环路"),
        (0, 4, ""), (3, 7, ""), (1, 8, ""), (2, 9, ""),
    ]
    for u, v, name in edges:
        length = _haversine_m(points[u][0], points[u][1], points[v][0], points[v][1])
        attrs = {"length": length, "highway": "residential"}
        if name:
            attrs["name"] = name
        graph.add_edge(u, v, 0, **attrs)
        graph.add_edge(v, u, 0, **attrs)
    return graph


@pytest.fixture
def graph():
    return _make_graph()


@pytest.fixture
def client(graph, tmp_path, monkeypatch):
    import config
    import api.routes as routes
    from app import create_app

    monkeypatch.setattr(config, "ROAD_CONDITION_ADMIN_PASSWORD", "test-pw-123")
    monkeypatch.setattr(config, "ROAD_CONDITION_ADMIN_TOKEN", "test-token-xyz")
    conditions = tmp_path / "road_conditions.json"
    conditions.write_text("[]\n", encoding="utf-8")
    monkeypatch.setenv("ROAD_CONDITIONS_FILE", str(conditions))
    monkeypatch.setattr(rc, "_CONDITIONS_FILE", str(conditions))
    monkeypatch.setattr(rc, "_cache", None)
    monkeypatch.setattr(rc, "_cache_mtime", 0.0)
    monkeypatch.setattr(rc, "_cache_error", None)
    monkeypatch.setattr(road_clues, "_CLUES_FILE", str(tmp_path / "clues.json"))
    monkeypatch.setattr(
        road_clues, "extract_notice_draft",
        lambda _text: (_ for _ in ()).throw(
            road_clues.ClueExtractionError("model calls disabled in API tests")),
    )
    road_clues.reset_collect_attempts()
    monkeypatch.setattr(routes, "_ensure_network", lambda: (graph, None))
    import agents.tools as agent_tools
    from spatial import network
    monkeypatch.setattr(network, "_G", graph)
    monkeypatch.setattr(agent_tools, "_ensure_graph", lambda: graph)
    app = create_app()
    app.config["TESTING"] = True
    yield app.test_client()


def _point_gcj(graph, u, v):
    lng = (graph.nodes[u]["x"] + graph.nodes[v]["x"]) / 2
    lat = (graph.nodes[u]["y"] + graph.nodes[v]["y"]) / 2
    return wgs84_to_gcj02(lng, lat)


def _snap(client, candidate, direction="both"):
    lng = candidate.get("snap_lng_gcj")
    lat = candidate.get("snap_lat_gcj")
    response = client.get("/api/road-conditions/snap", query_string={
        "lng": lng, "lat": lat, "u": candidate["u"], "v": candidate["v"],
        "key": candidate["key"], "direction": direction,
    }, headers=HEADERS)
    assert response.status_code == 200, response.get_json()
    return response.get_json()["data"]["snap"]


def _detail(client, clue_id):
    response = client.get(f"/api/manager/clues/{clue_id}", headers=HEADERS)
    assert response.status_code == 200, response.get_json()
    return response.get_json()["data"]["clue"]


def _adopt(client, clue_id, *, action="closure", modes=("walk",), note=None,
           clue_ids=None, start=None, end=None, candidate_index=0):
    clue = _detail(client, clue_id)
    if clue["status"] == "pending":
        reviewed = client.patch(f"/api/manager/clues/{clue_id}", json={
            "status": "reviewing",
        }, headers=HEADERS)
        assert reviewed.status_code == 200, reviewed.get_json()
        clue = _detail(client, clue_id)
    candidate = clue["edge_candidates"][candidate_index]
    snap = _snap(client, candidate)
    now = time.time()
    body = {
        "type": clue["draft"].get("event_type") or "construction",
        "name": (clue["summary"] or "线索采纳")[:30],
        "description": "由线索复核采纳",
        "direction": "both",
        "action": action,
        "affected_modes": list(modes),
        "start_time": now - 1 if start is None else start,
        "end_time": now + 1800 if end is None else end,
        "review_note": note or "核对原始通知与候选道路，确认时间与影响方式。",
        "lng": snap["snap_lng_gcj"],
        "lat": snap["snap_lat_gcj"],
        "edge_ref": {"u": snap["u"], "v": snap["v"], "key": snap["key"]},
        "binding_token": snap["binding_token"],
        "clue_ids": clue_ids or [],
    }
    return client.post(f"/api/manager/clues/{clue_id}/adopt", json=body, headers=HEADERS)


def test_clue_endpoints_require_admin(client):
    assert client.get("/api/manager/clues").status_code == 401
    assert client.post("/api/manager/clues", json={}).status_code == 401
    assert client.get("/api/manager/clues/does-not-exist").status_code == 401
    assert client.post(
        "/api/manager/clues/one/source-relationships", json={},
    ).status_code == 401


def test_manager_can_record_audited_source_relationship(client):
    first = road_clues.create_clue({
        "kind": "ugc_report", "summary": "道路施工通知甲",
        "source_url": "https://example.org/notice-a",
        "valid_from": 4102444800, "valid_to": 4102444900,
        "draft": {"event_type": "construction"}, "edge_candidates": [],
    })
    second = road_clues.create_clue({
        "kind": "ugc_report", "summary": "道路施工通知乙",
        "source_url": "https://another.example.org/notice-a",
        "valid_from": 4102445000, "valid_to": 4102445100,
        "draft": {"event_type": "construction"}, "edge_candidates": [],
    })

    response = client.post(
        f"/api/manager/clues/{first['clue_id']}/source-relationships",
        json={
            "other_clue_id": second["clue_id"],
            "status": "independent_verified",
            "note": "分别核对原始发布单位与通知页面，确认两条信息独立发布。",
        }, headers=HEADERS,
    )

    assert response.status_code == 200, response.get_json()
    relationship = response.get_json()["data"]["relationship"]
    assert relationship["status"] == "independent_verified"
    assert relationship["basis"] == "human_review"
    detail = _detail(client, first["clue_id"])
    assert detail["source_relationship_reviews"][0]["other_clue_id"] == second["clue_id"]
    assert detail["source_relationship_reviews"][0]["reviewed_by"] == "token"


def test_manager_source_relationship_review_validates_evidence_and_target(client):
    first = road_clues.create_clue({
        "kind": "ugc_report", "summary": "来源关系复核测试",
        "draft": {"event_type": "construction"}, "edge_candidates": [],
    })
    response = client.post(
        f"/api/manager/clues/{first['clue_id']}/source-relationships",
        json={"other_clue_id": "missing", "status": "unknown", "note": "short"},
        headers=HEADERS,
    )
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_source_relationship"


def test_ugc_report_converts_wgs84_and_finds_candidates(client, graph):
    lng_wgs, lat_wgs = graph.nodes[1]["x"], graph.nodes[1]["y"]
    response = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "自强路路面施工",
        "coord": {"lng": lng_wgs, "lat": lat_wgs, "crs": "WGS84"},
        "crs": "WGS84", "description": "路面正在施工，行人和自行车难以通过。",
    }, headers=HEADERS)
    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["status"] == "pending"
    assert clue["candidate_count"] > 0
    expected_lng, expected_lat = wgs84_to_gcj02(lng_wgs, lat_wgs)
    assert abs(clue["location"]["lng"] - expected_lng) < 1e-7
    assert abs(clue["location"]["lat"] - expected_lat) < 1e-7
    assert abs(clue["location"]["lng"] - lng_wgs) > 0.001


def test_ugc_report_extracts_road_segment_fields_and_builds_candidates(
        client, graph, monkeypatch):
    valid_from = datetime.now(timezone.utc) - timedelta(minutes=1)
    valid_to = valid_from + timedelta(hours=2)
    extracted = {
        "summary": "自强大道施工限制步行通行",
        "draft": {
            "event_type": "construction",
            "road_hint": "自强大道",
            "road_segments": [{
                "road_hint": "自强大道（东门路口—北门路口）",
                "start_location_hint": "东门路口",
                "end_location_hint": "北门路口",
            }],
            "action": "closure",
            "blocked_modes": ["walk"],
            "affected_modes": ["walk"],
            "valid_from": valid_from.isoformat(),
            "valid_to": valid_to.isoformat(),
            "evidence": ["禁止行人通行"],
        },
    }
    observed = []
    monkeypatch.setattr(
        road_clues, "extract_notice_draft",
        lambda text: observed.append(text) or extracted,
    )

    response = client.post("/api/manager/clues", json={
        "kind": "ugc_report",
        "description": "我在自强大道看到施工，东门路口到北门路口禁止行人通行。",
    }, headers=HEADERS)

    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert observed == ["我在自强大道看到施工，东门路口到北门路口禁止行人通行。"]
    assert clue["draft"]["road_hint"] == "自强大道"
    assert clue["draft"]["road_segments"][0]["start_location_hint"] == "东门路口"
    assert clue["draft"]["road_segments"][0]["end_location_hint"] == "北门路口"
    assert clue["valid_from"] is not None and clue["valid_to"] is not None
    assert "ugc_text_fields_drafted" in clue["source_tags"]
    assert clue["candidate_count"] > 0
    assert any(edge["road_name"] == "自强大道" for edge in clue["edge_candidates"])
    assert clue["status"] == "pending"
    assert clue["audit"][0]["actor"] == "token"
    assert rc.list_conditions(include_inactive=True, strict=True) == []


def test_ugc_report_keeps_original_text_when_extraction_is_unavailable(client, monkeypatch):
    def unavailable(_text):
        raise road_clues.ClueExtractionError("text model unavailable")

    monkeypatch.setattr(road_clues, "extract_notice_draft", unavailable)
    report_text = "桂园一路现场施工，路边围挡占用一侧人行空间。"
    response = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "description": report_text,
    }, headers=HEADERS)

    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["raw_text"] == report_text
    assert clue["draft"]["description"] == report_text
    assert "ugc_text_fields_unavailable" in clue["source_tags"]
    assert clue["status"] == "pending"
    assert rc.list_conditions(include_inactive=True, strict=True) == []


def test_ugc_report_rejects_unknown_crs(client):
    response = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "自强路",
        "coord": {"lng": 114.36, "lat": 30.53},
        "description": "未说明坐标系",
    }, headers=HEADERS)
    assert response.status_code == 400
    assert response.get_json()["error"] == "coord_crs_required"


def test_ugc_report_far_from_road_gets_no_verified_candidate(client):
    response = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "东湖边（远离路网）",
        "coord": {"lng": 114.38, "lat": 30.545, "crs": "GCJ02"},
        "crs": "GCJ02", "description": "远处看到施工，但附近没有可绑定道路。",
    }, headers=HEADERS)
    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["candidate_count"] == 0
    patched = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "candidate_point": {"lng": 114.38, "lat": 30.545},
    }, headers=HEADERS)
    assert patched.status_code == 400
    assert patched.get_json()["error"] == "too_far_from_road"


def test_clue_patch_does_not_save_candidate_when_another_field_is_invalid(client, graph):
    created = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "未指定道路的测试线索",
        "description": "用于验证失败修改不会留下部分数据。",
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue_id = created.get_json()["data"]["clues"][0]["clue_id"]
    assert _detail(client, clue_id)["candidate_count"] == 0

    lng, lat = _point_gcj(graph, 1, 2)
    response = client.patch(f"/api/manager/clues/{clue_id}", json={
        "candidate_point": {"lng": lng, "lat": lat},
        "status": "adopted",
    }, headers=HEADERS)

    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"] == "invalid_field"
    assert _detail(client, clue_id)["candidate_count"] == 0


@pytest.mark.parametrize(("changes", "expected_error"), [
    ({"type": []}, "invalid_type"),
    ({"direction": []}, "invalid_direction"),
    ({"action": []}, "invalid_action"),
    ({"affected_modes": [[]]}, "invalid_modes"),
    ({"action": None, "blocked_modes": [{}]}, "invalid_modes"),
])
def test_adopt_rejects_unhashable_enum_inputs_as_bad_request(
        client, changes, expected_error):
    body = {
        "type": "construction", "direction": "both", "action": "closure",
        "affected_modes": ["walk"], "blocked_modes": ["walk"],
        **changes,
    }

    response = client.post(
        "/api/manager/clues/test-clue/adopt", json=body, headers=HEADERS,
    )

    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"] == expected_error


def test_management_registry_requires_traceable_review_record(client):
    response = client.post("/api/manager/clues", json={
        "kind": "management_registry",
        "record_id": "SIM-ROAD-001",
        "source_unit": "校园道路管理模拟登记",
        "summary": "自强大道局部施工登记",
        "event_type": "construction",
        "road_hint": "自强大道",
        "place": "自强大道中段",
        "description": "模拟登记：施工占用一侧步行空间，需确认绕行范围。",
        "action": "closure",
        "affected_modes": ["walk"],
        "direction": "both",
    }, headers=HEADERS)

    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["kind"] == "management_registry"
    assert clue["source_label"] == "校园管理登记"
    assert clue["trust_level"] == "A"
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert "SIM-ROAD-001" in clue["raw_text"]
    assert clue["draft"]["event_type"] == "construction"
    assert clue["draft"]["road_hint"] == "自强大道"
    assert clue["draft"]["action"] == "closure"
    assert clue["draft"]["affected_modes"] == ["walk"]
    assert clue["candidate_count"] > 0
    assert not rc.list_conditions(strict=True)


@pytest.mark.parametrize("missing", ["record_id", "source_unit", "road_hint"])
def test_management_registry_rejects_incomplete_registration(client, missing):
    body = {
        "kind": "management_registry",
        "record_id": "SIM-ROAD-002",
        "source_unit": "校园道路管理模拟登记",
        "summary": "自强大道施工登记",
        "event_type": "construction",
        "road_hint": "自强大道",
        "description": "施工期间步行路线需要现场确认。",
        "action": "closure",
        "affected_modes": ["walk"],
        "direction": "both",
    }
    body.pop(missing)

    response = client.post("/api/manager/clues", json=body, headers=HEADERS)

    assert response.status_code == 400, response.get_json()
    assert response.get_json()["error"] == "invalid_clue_source"
    assert not road_clues.list_clues()


def test_management_registry_and_notice_merge_into_route_constraint(client, graph):
    management = client.post("/api/manager/clues", json={
        "kind": "management_registry",
        "record_id": "SIM-ROAD-003",
        "source_unit": "校园道路管理模拟登记",
        "summary": "自强大道施工登记",
        "event_type": "construction",
        "road_hint": "自强大道",
        "description": "模拟登记：步行通道临时封闭，开放时间待核对。",
        "action": "closure",
        "affected_modes": ["walk"],
        "direction": "both",
    }, headers=HEADERS)
    assert management.status_code == 201, management.get_json()
    management_clue = management.get_json()["data"]["clues"][0]

    notice = client.post("/api/manager/clues", json={
        "kind": "official_notice", "manual": True,
        "raw_text": "模拟通知：自强大道施工期间步行通道封闭。",
        "draft": {
            "event_type": "construction", "road_hint": "自强大道",
            "action": "closure", "affected_modes": ["walk"],
        },
    }, headers=HEADERS)
    assert notice.status_code == 201, notice.get_json()
    notice_clue = notice.get_json()["data"]["clues"][0]

    adopted = _adopt(
        client, management_clue["clue_id"], action="closure", modes=("walk",),
        clue_ids=[notice_clue["clue_id"]], candidate_index=1,
    )
    assert adopted.status_code == 201, adopted.get_json()
    condition = adopted.get_json()["data"]["condition"]
    assert set(condition["source"]["clue_kinds"].values()) == {
        "management_registry", "official_notice",
    }
    assert len(condition["source"]["source_labels"]) == 2

    route = client.post("/api/route", json={
        "start": {"type": "coord", "coordinates": {
            "lng": graph.nodes[0]["x"], "lat": graph.nodes[0]["y"]}},
        "end": {"type": "coord", "coordinates": {
            "lng": graph.nodes[3]["x"], "lat": graph.nodes[3]["y"]}},
        "travel_mode": "walk", "strategy": "shortest",
    })
    assert route.status_code == 200, route.get_json()
    result = route.get_json()["data"]
    assert result["route_verification"]["status"] == "pass"
    assert result["road_conditions_applied"] >= 1
    assert (1, 2, 0) not in {tuple(edge) for edge in result["recommended_edge_ids"]}


def test_official_notice_extraction_failure_returns_502_without_fake_clue(client, monkeypatch):
    def fail(_text):
        raise road_clues.ClueExtractionError("model down")

    monkeypatch.setattr(road_clues, "extract_notice_draft", fail)
    response = client.post("/api/manager/clues", json={
        "kind": "official_notice",
        "raw_text": "通知：自强大道施工，禁止通行，请师生绕行。",
    }, headers=HEADERS)
    assert response.status_code == 502
    assert response.get_json()["error"] == "notice_extraction_failed"
    assert road_clues.list_clues() == []


def test_official_notice_low_confidence_then_adopt_publishes_event(client, graph, monkeypatch):
    now = datetime.now(timezone.utc)
    initial_version = client.get("/api/road-conditions?version_only=1").get_json()[
        "data"]["active_event_version"]
    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda _text: {
        "summary": "自强大道施工封闭",
        "confidence": 0.42,
        "draft": {
            "event_type": "construction", "road_hint": "自强大道",
            "valid_from": (now - timedelta(minutes=5)).isoformat(),
            "valid_to": (now + timedelta(hours=2)).isoformat(),
        },
    })
    created = client.post("/api/manager/clues", json={
        "kind": "official_notice",
        "raw_text": "通知：自强大道自今日起进行路面施工，施工期间禁止通行，请师生绕行。",
        "source_url": "https://example.org/notice",
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert clue["trust_level"] == "A"
    assert clue["candidate_count"] >= 1
    assert any(item["road_name"] == "自强大道" for item in clue["edge_candidates"])
    assert clue["raw_text"].startswith("通知")
    assert clue["source_url"] == "https://example.org/notice"
    after_create = client.get("/api/road-conditions?version_only=1").get_json()[
        "data"]["active_event_version"]
    assert after_create == initial_version

    route_payload = {
        "start": {"type": "coord", "name": "起点", "coordinates": {
            "lng": graph.nodes[0]["x"], "lat": graph.nodes[0]["y"]}},
        "end": {"type": "coord", "name": "终点", "coordinates": {
            "lng": graph.nodes[3]["x"], "lat": graph.nodes[3]["y"]}},
        "travel_mode": "walk", "strategy": "shortest",
    }
    baseline = client.post("/api/route", json=route_payload)
    assert baseline.status_code == 200, baseline.get_json()
    baseline_data = baseline.get_json()["data"]
    baseline_edges = {tuple(edge) for edge in baseline_data["shortest_edge_ids"]}

    adopted = _adopt(client, clue["clue_id"], candidate_index=1)
    assert adopted.status_code == 201, adopted.get_json()
    data = adopted.get_json()["data"]
    condition = data["condition"]
    assert condition["source"]["kind"] == "clue"
    assert condition["source"]["primary_clue_id"] == clue["clue_id"]
    assert condition["source"]["clue_ids"] == [clue["clue_id"]]
    assert data["clues"][0]["status"] == "adopted"
    assert data["clues"][0]["condition_ids"] == [condition["id"]]

    public = client.get("/api/road-conditions")
    assert public.status_code == 200
    assert any(item["id"] == condition["id"] for item in public.get_json()["data"]["conditions"])

    closed = {tuple(edge) for edge in condition["edge"]["edges"]}
    assert closed & baseline_edges
    replanned = client.post("/api/route/replan", json={
        "route_state": baseline_data["route_state"],
        "change": {"refresh_road_conditions": True},
    })
    assert replanned.status_code == 200, replanned.get_json()
    replanned_data = replanned.get_json()["data"]
    assert (replanned_data["route_state"]["road_condition_version"]
            == public.get_json()["data"]["active_event_version"])
    verification = replanned_data["route_verification"]
    assert verification["status"] == "pass"
    assert verification["event_registry_version"] == replanned_data["route_state"]["road_condition_version"]
    # The time-dependent edge projections are not the published event record.
    assert verification["event_version"] != verification["event_registry_version"]
    replanned_edges = {tuple(edge) for edge in replanned_data["shortest_edge_ids"]}
    assert not (closed & replanned_edges)

    repeated = _adopt(client, clue["clue_id"], candidate_index=1)
    assert repeated.status_code == 200
    assert repeated.get_json()["data"]["already_adopted"] is True
    stored = rc.list_conditions(include_inactive=True, strict=True)
    assert len(stored) == 1

    route = client.post("/api/route", json=route_payload)
    assert route.status_code == 200, route.get_json()
    route_edges = {tuple(edge) for edge in route.get_json()["data"]["shortest_edge_ids"]}
    assert not (closed & route_edges)


def test_vision_clue_road_suggestion_uses_only_selected_candidate(client, graph, monkeypatch):
    from storage import database, vision_repository
    import api.routes as routes

    first = {"kind": "possible_flooding", "review_required": True, "auto_publish": False,
             "reason": "第一处疑似积水", "confidence": 0.7}
    second = {"kind": "possible_flooding", "review_required": True, "auto_publish": False,
              "reason": "第二处疑似积水", "confidence": 0.7}
    job = {"job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e", "purpose": "operational",
           "media_kind": "image", "status": "needs_review", "captured_at": datetime.now(timezone.utc),
           "result": {"candidates": [first, second]}, "anchor_gcj": {"lng": 114.36, "lat": 30.53}}
    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args, **_kwargs: job)
    seen = []
    lng, lat = _point_gcj(graph, 1, 2)

    def suggest(selected_job, _graph):
        seen.extend(selected_job["result"]["candidates"])
        return {"suggested_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道",
                "dist_m": 1.0, "snap_lng_gcj": lng, "snap_lat_gcj": lat,
                "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]], "edges": [[1, 2, 0]]}]}

    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", suggest)
    response = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 1,
    }, headers=HEADERS)
    assert response.status_code == 201, response.get_json()
    assert seen == [second]
    assert job["result"]["candidates"] == [first, second]


def test_vision_clue_uses_candidate_specific_projection_before_job_wide_roads(client, graph, monkeypatch):
    from storage import database, vision_repository
    import api.routes as routes

    target_lng, target_lat = _point_gcj(graph, 4, 5)
    other_lng, other_lat = _point_gcj(graph, 1, 2)
    selected = {"kind": "possible_flooding", "review_required": True, "auto_publish": False,
                "reason": "第二处影像候选", "confidence": 0.6,
                "road_association": {"status": "matched", "ranked_edges": [{
                    "u": 4, "v": 5, "key": 0,
                    "snap_lng_gcj": target_lng, "snap_lat_gcj": target_lat,
                    "road_name": "北环路", "dist_m": 40,
                }]}}
    job = {"job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e", "purpose": "operational",
           "media_kind": "image", "status": "needs_review", "captured_at": datetime.now(timezone.utc),
           "result": {"candidates": [selected]}, "anchor_gcj": {"lng": other_lng, "lat": other_lat}}
    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args, **_kwargs: job)
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda *_args: {
        "suggested_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 0,
                             "snap_lng_gcj": other_lng, "snap_lat_gcj": other_lat,
                             "geometry_gcj": [[other_lng, other_lat], [other_lng + 0.0001, other_lat]]}],
    })

    response = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["edge_candidates"][0]["road_name"] == "北环路"
    assert clue["vision_candidate_index"] == 0
    assert clue["edge_candidates"][0]["distance_m"] < 2


def test_confirmed_construction_candidate_can_be_reviewed_as_construction_clue(client, graph, monkeypatch):
    from storage import database, vision_repository
    import api.routes as routes

    candidate = {"kind": "possible_construction", "review_required": True, "auto_publish": False,
                 "reason": "疑似施工物体，需核对", "confidence": 0.2,
                 "evidence": {"summary": {"model_revision": "model-test", "model_label": "barrier",
                     "region_polygon": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.8], [0.1, 0.8]]}}}
    job = {"job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e", "purpose": "operational",
           "media_kind": "image", "status": "needs_review", "captured_at": datetime.now(timezone.utc),
           "result": {"candidates": [candidate]},
           "candidate_reviews": {"0": {"status": "confirmed"}},
           "anchor_gcj": {"lng": 114.36, "lat": 30.53}}
    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args, **_kwargs: job)
    lng, lat = _point_gcj(graph, 1, 2)
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda *_args: {
        "suggested_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 0,
                             "snap_lng_gcj": lng, "snap_lat_gcj": lat,
                             "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]]}],
    })
    response = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["draft"]["event_type"] == "construction"
    assert clue["source_label"] == "现场影像"
    assert clue["vision_flags"]["onsite_notice_ocr"]["status"] == "unavailable"
    assert clue["vision_flags"]["field_notice_extraction"] == {"status": "not_run", "fields": []}
    assert "onsite_ocr_unavailable" in clue["source_tags"]
    assert not rc.list_conditions(strict=True)
    adopted = _adopt(client, clue["clue_id"], action="notice")
    assert adopted.status_code == 201, adopted.get_json()
    event = adopted.get_json()["data"]["condition"]
    assert event["type"] == "construction"
    evidence = event["source"]["vision_evidence"][0]
    assert evidence["job_id"] == job["job_id"]
    assert evidence["candidate"]["model_revision"] == "model-test"
    assert evidence["candidate"]["region_polygon"] == candidate["evidence"]["summary"]["region_polygon"]


def test_construction_vision_clue_keeps_onsite_ocr_and_projected_road_evidence(
        client, graph, monkeypatch, tmp_path):
    from storage import database, vision_repository
    from spatial import notice_ocr
    import config

    image_path = tmp_path / "field.jpg"
    image_path.write_bytes(b"validated by mocked OCR")
    monkeypatch.setattr(config, "VISION_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(database, "initialize", lambda *_args: None)
    lng, lat = _point_gcj(graph, 1, 2)
    candidate = {
        "kind": "possible_construction", "review_required": True, "auto_publish": False,
        "reason": "疑似施工物体，需核对", "confidence": 0.42,
        "evidence": {"summary": {"model_revision": "model-test", "model_label": "barrier",
            "region_polygon": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.8], [0.1, 0.8]]}},
        "road_association": {"status": "matched", "basis": "candidate_region_projection",
            "calibration_status": "calibrated", "score_semantics": "overlap_ratio_not_probability",
            "selected_edge": {"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "score": 0.62},
            "ranked_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "score": 0.62,
                               "snap_lng_gcj": lng, "snap_lat_gcj": lat}]},
    }
    job = {
        "job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e", "purpose": "operational",
        "media_kind": "image", "media_path": image_path.name, "status": "needs_review",
        "captured_at": datetime.now(timezone.utc), "result": {"candidates": [candidate]},
        "candidate_reviews": {"0": {"status": "confirmed", "reviewed_by": "tester",
                                      "reviewed_at": datetime.now(timezone.utc).isoformat()}},
    }
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args: job)
    monkeypatch.setattr(notice_ocr, "recognize_notice_file", lambda path: notice_ocr.NoticeOCRResult(
        text="自强大道施工，步行通道临时调整", lines=("自强大道施工，步行通道临时调整",), scores=(0.9,)))
    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda text: {
        "summary": "自强大道施工，步行通道临时调整",
        "confidence": 0.84,
        "draft": {"event_type": "construction", "road_hint": "自强大道",
                  "action": "notice", "affected_modes": ["walk"],
                  "valid_to": "2026-12-31T18:00:00+08:00",
                  "evidence": ["步行通道临时调整"]},
    })

    created = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)

    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["raw_text"] == "自强大道施工，步行通道临时调整"
    assert "local_onsite_ocr" in clue["source_tags"]
    assert clue["vision_flags"]["onsite_notice_ocr"] == {"status": "recognized", "line_count": 1}
    assert clue["vision_flags"]["field_notice_extraction"] == {
        "status": "draft_ready",
        "fields": ["event_type", "road_hint", "action", "affected_modes", "valid_to", "evidence"],
    }
    assert clue["draft"]["road_hint"] == "自强大道"
    assert clue["draft"]["action"] == "notice"
    assert clue["draft"]["affected_modes"] == ["walk"]
    assert "onsite_notice_fields_drafted" in clue["source_tags"]
    assert clue["draft"]["source_excerpt"] == "自强大道施工，步行通道临时调整"
    assert clue["edge_candidates"][0]["road_name"] == "自强大道"

    adopted = _adopt(client, clue["clue_id"], action="notice")
    assert adopted.status_code == 201, adopted.get_json()
    event_evidence = adopted.get_json()["data"]["condition"]["source"]["vision_evidence"][0]["candidate"]
    assert event_evidence["region_polygon"] == candidate["evidence"]["summary"]["region_polygon"]
    assert event_evidence["road_association"]["selected_edge"]["road_name"] == "自强大道"
    assert event_evidence["onsite_notice_ocr"] == {"status": "recognized", "line_count": 1}
    assert event_evidence["field_notice_extraction"]["status"] == "draft_ready"

    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda _text: (_ for _ in ()).throw(
        road_clues.ClueExtractionError("model unavailable")))
    fallback = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert fallback.status_code == 201, fallback.get_json()
    fallback_clue = fallback.get_json()["data"]["clues"][0]
    assert fallback_clue["raw_text"] == "自强大道施工，步行通道临时调整"
    assert fallback_clue["vision_flags"]["field_notice_extraction"] == {
        "status": "unavailable", "fields": [],
    }
    assert "onsite_notice_fields_unavailable" in fallback_clue["source_tags"]


@pytest.mark.skipif(os.getenv("RUN_REAL_CONSTRUCTION_WORKER") != "1", reason="explicit real-model opt-in")
def test_historical_photo_real_model_through_isolated_clue_and_notice(client, graph, monkeypatch):
    """Real pixels/model; repository, timestamp and road association are simulated."""
    from pathlib import Path
    from storage import database, vision_repository
    from vision.construction_assist import run_construction_assist
    import api.routes as routes

    image = Path("output/experiments/scene_sources_audit/field_day4_images/image1.jpeg").resolve()
    model_dir = validation_resource("owlvit_onnx_int8_20261221_opset18")
    runtime = validation_resource("construction_onnx_runtime_20261221", "Scripts", "python.exe")
    screened = run_construction_assist(
        image, model_dir=str(model_dir), runtime_python=str(runtime),
        max_frame_pixels=12_500_000, deadline=time.monotonic()+120, cancel_check=lambda: False,
    )
    assert screened["candidate_count"] > 0
    job = {"job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e", "purpose": "operational",
           "media_kind": "image", "status": "needs_review",
           # This is a simulated timestamp solely to exercise the current-event gate.
           "captured_at": datetime.now(timezone.utc),
           "result": {"candidates": screened["candidates"]},
           "candidate_reviews": {"0": {"status": "confirmed"}},
           "anchor_gcj": {"lng": 114.36, "lat": 30.53}}
    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args, **_kwargs: job)
    lng, lat = _point_gcj(graph, 1, 2)
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda *_args: {
        "suggested_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 0,
                             "snap_lng_gcj": lng, "snap_lat_gcj": lat,
                             "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]]}],
    })
    created = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["draft"]["event_type"] == "construction"
    assert not rc.list_conditions(strict=True)
    # This notice and its road binding are fabricated for the isolated test.
    notice = client.post("/api/manager/clues", json={
        "kind": "official_notice", "manual": True,
        "raw_text": "模拟通知：自强大道局部施工，请步行人员留意。",
        "draft": {"event_type": "construction", "road_hint": "自强大道", "action": "notice"},
    }, headers=HEADERS)
    assert notice.status_code == 201, notice.get_json()
    notice_clue = notice.get_json()["data"]["clues"][0]
    adopted = _adopt(client, clue["clue_id"], action="notice", modes=("walk",),
                     clue_ids=[notice_clue["clue_id"]])
    assert adopted.status_code == 201, adopted.get_json()
    event = adopted.get_json()["data"]["condition"]
    assert set(event["source"]["clue_kinds"].values()) == {"vision", "official_notice"}
    request = {"start": {"type": "coord", "coordinates": {"lng": graph.nodes[0]["x"], "lat": graph.nodes[0]["y"]}},
               "end": {"type": "coord", "coordinates": {"lng": graph.nodes[3]["x"], "lat": graph.nodes[3]["y"]}},
               "travel_mode": "walk", "strategy": "shortest"}
    route = client.post("/api/route", json=request)
    assert route.status_code == 200, route.get_json()
    assert event["id"] in [row["id"] for row in route.get_json()["data"]["route_events"]]


@pytest.mark.skipif(os.getenv("RUN_REAL_CONSTRUCTION_DB") != "1", reason="explicit isolated database and model opt-in")
def test_historical_photo_real_worker_database_and_simulated_event(
    client, graph, monkeypatch, tmp_path, isolated_test_database,
):
    """Real upload, PostgreSQL and models; timestamp/road/notice are simulated."""
    from io import BytesIO
    from pathlib import Path
    import api.routes as routes
    import config
    from storage import database, vision_repository
    from vision import worker
    from vision.engine import OnnxDetector

    db_url = isolated_test_database
    client.application.config["DATABASE_URL"] = db_url
    monkeypatch.setattr(config, "VISION_UPLOAD_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_ENABLED", True)
    model_dir = validation_resource("owlvit_onnx_int8_20261221_opset18")
    runtime = validation_resource("construction_onnx_runtime_20261221", "Scripts", "python.exe")
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(config, "VISION_CONSTRUCTION_RUNTIME_PYTHON", str(runtime))
    monkeypatch.setattr(routes, "_vision_inference_readiness", lambda *_: (True, True, True, True))
    database.initialize(db_url)
    # A persistent, dedicated test database may contain an earlier queued
    # operational job. Retire only those queued test jobs so this worker call
    # deterministically processes the image uploaded below.
    with database.connect(db_url) as conn:
        conn.execute(
            "UPDATE manager_vision_job SET status='cancelled', lease_until=NULL, updated_at=now()"
            " WHERE purpose='operational' AND status='queued' AND deleted_at IS NULL"
        )
    image = Path("output/experiments/scene_sources_audit/field_day4_images/image1.jpeg").read_bytes()
    lng, lat = _point_gcj(graph, 1, 2)
    uploaded = client.post("/api/manager/vision-jobs", data={
        "media": (BytesIO(image), "historical-simulated.jpeg"),
        "captured_at": str(time.time()), "lng": str(lng), "lat": str(lat),
    }, headers=HEADERS, content_type="multipart/form-data")
    assert uploaded.status_code == 202, uploaded.get_json()
    job_id = uploaded.get_json()["data"]["job"]["job_id"]
    detector = OnnxDetector(str(model_resource("visdrone-rtdetrv4-s.onnx")))
    outcome = worker.process_next_job(db_url, "isolated-real-construction", detector=detector)
    assert outcome == {"job_id": job_id, "status": "needs_review"}
    job = vision_repository.get_job(db_url, job_id)
    assert job["result"]["construction_assistance"]["status"] == "completed"
    candidates = job["result"]["candidates"]
    index = next(i for i, candidate in enumerate(candidates)
                 if candidate.get("kind") == "possible_construction")
    reviewed = client.post(f"/api/manager/vision-jobs/{job_id}/candidates/{index}/review", json={
        "status": "confirmed", "note": "隔离测试：仅确认候选画框。",
    }, headers=HEADERS)
    assert reviewed.status_code == 200, reviewed.get_json()
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda *_: {
        "suggested_edges": [{"u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 0,
                             "snap_lng_gcj": lng, "snap_lat_gcj": lat,
                             "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]]}],
    })
    created = client.post("/api/manager/clues/from-vision", json={
        "job_id": job_id, "candidate_index": index,
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert not rc.list_conditions(strict=True)
    notice = client.post("/api/manager/clues", json={
        "kind": "official_notice", "manual": True,
        "raw_text": "模拟通知：自强大道局部施工，请步行人员留意。",
        "draft": {"event_type": "construction", "road_hint": "自强大道", "action": "notice"},
    }, headers=HEADERS)
    assert notice.status_code == 201, notice.get_json()
    adopted = _adopt(client, clue["clue_id"], action="notice", modes=("walk",),
                     clue_ids=[notice.get_json()["data"]["clues"][0]["clue_id"]])
    assert adopted.status_code == 201, adopted.get_json()
    event = adopted.get_json()["data"]["condition"]
    assert set(event["source"]["clue_kinds"].values()) == {"vision", "official_notice"}
    assert event["source"]["vision_evidence"][0]["job_id"] == job_id
    request = {"start": {"type": "coord", "coordinates": {"lng": graph.nodes[0]["x"], "lat": graph.nodes[0]["y"]}},
               "end": {"type": "coord", "coordinates": {"lng": graph.nodes[3]["x"], "lat": graph.nodes[3]["y"]}},
               "travel_mode": "walk", "strategy": "shortest"}
    route = client.post("/api/route", json=request)
    assert route.status_code == 200, route.get_json()
    assert event["id"] in [row["id"] for row in route.get_json()["data"]["route_events"]]


def test_vision_clue_creation_and_adoption(client, graph, monkeypatch):
    from storage import database, vision_repository
    import api.routes as routes

    candidate = {
        "kind": "possible_flooding", "review_required": True, "auto_publish": False,
        "reason": "路面出现疑似积水区域，需要人工核对。",
        "confidence": 0.7,
    }
    job = {
        "job_id": "a6f6c6b1-d237-43fa-8ea2-b01ae48a3e8e",
        "purpose": "operational", "media_kind": "image", "status": "needs_review",
        "captured_at": datetime.now(timezone.utc),
        "result": {"candidates": [candidate]},
        "anchor_gcj": {"lng": 114.36, "lat": 30.53},
    }
    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", lambda *_args, **_kwargs: dict(job))
    lng, lat = _point_gcj(graph, 1, 2)
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda _job, _graph: {
        "suggested_edges": [{
            "u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 1.0,
            "snap_lng_gcj": lng, "snap_lat_gcj": lat,
            "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]],
            "edges": [[1, 2, 0]], "chain_length_m": 80.0, "score": 0.6,
        }],
    })
    created = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    data = created.get_json()["data"]
    assert data["publishable"] is False
    assert "候选尚未单独确认" in data["publish_blockers"]
    clue = data["clues"][0]
    assert clue["kind"] == "vision"
    assert clue["trust_level"] == "B"
    assert clue["draft"]["event_type"] == "flooding"
    assert clue["candidate_count"] == 1
    blocked = _adopt(client, clue["clue_id"])
    assert blocked.status_code == 409
    assert blocked.get_json()["error"] == "clue_source_not_publishable"
    invalid = client.post("/api/manager/clues/from-vision", json={
        "job_id": job["job_id"], "candidate_index": 5,
    }, headers=HEADERS)
    assert invalid.status_code == 409
    assert invalid.get_json()["error"] == "vision_candidate_invalid"

    job["candidate_reviews"] = {
        "0": {"status": "confirmed", "reviewed_by": "tester",
              "reviewed_at": datetime.now(timezone.utc).isoformat()},
    }
    clue_detail = _detail(client, clue["clue_id"])
    candidate_snap = _snap(client, clue_detail["edge_candidates"][0])
    base = {
        "type": "flooding", "name": "影像线索",
        "lng": candidate_snap["snap_lng_gcj"], "lat": candidate_snap["snap_lat_gcj"],
        "edge_ref": {"u": candidate_snap["u"], "v": candidate_snap["v"],
                     "key": candidate_snap["key"]},
        "binding_token": candidate_snap["binding_token"],
        "review_note": "核对影像候选与道路绑定，确认积水影响范围。",
    }
    no_action = client.post(f"/api/manager/clues/{clue['clue_id']}/adopt", json={
        **base, "blocked_modes": ["walk"], "end_time": time.time() + 1800,
    }, headers=HEADERS)
    assert no_action.status_code == 400
    no_end = client.post(f"/api/manager/clues/{clue['clue_id']}/adopt", json={
        **base, "action": "closure", "affected_modes": ["walk"],
    }, headers=HEADERS)
    assert no_end.status_code == 400

    adopted = _adopt(client, clue["clue_id"])
    assert adopted.status_code == 201, adopted.get_json()
    condition = adopted.get_json()["data"]["condition"]
    assert condition["source"]["kind"] == "clue"
    assert 8 <= len(condition["source"]["field_confirmation"]) <= 300


def test_vision_trial_and_replay_cannot_be_adopted(client, graph, monkeypatch):
    from storage import database, vision_repository
    import api.routes as routes

    candidate = {
        "kind": "possible_flooding", "review_required": True, "auto_publish": False,
        "reason": "疑似积水", "confidence": 0.6,
    }
    base_job = {
        "job_id": "b7f6c6b1-d237-43fa-8ea2-b01ae48a3e8e",
        "purpose": "trial", "media_kind": "image",
        "status": "queued",
        "captured_at": datetime(2020, 1, 1, tzinfo=timezone.utc),
        "result": {"candidates": [candidate], "research_replay": {"source": "test"}},
    }
    jobs = {}

    def get_job(_url, job_id):
        return dict(jobs.get(job_id))

    monkeypatch.setattr(database, "initialize", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vision_repository, "get_job", get_job)
    lng, lat = _point_gcj(graph, 1, 2)
    monkeypatch.setattr(routes, "_vision_suggested_edges_for_job", lambda _job, _graph: {
        "suggested_edges": [{
            "u": 1, "v": 2, "key": 0, "road_name": "自强大道", "dist_m": 1.0,
            "snap_lng_gcj": lng, "snap_lat_gcj": lat,
            "geometry_gcj": [[lng, lat], [lng + 0.0001, lat]],
            "edges": [[1, 2, 0]], "chain_length_m": 80.0,
        }],
    })
    jobs[base_job["job_id"]] = dict(base_job)
    created = client.post("/api/manager/clues/from-vision", json={
        "job_id": base_job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert created.status_code == 201
    data = created.get_json()["data"]
    assert data["publishable"] is False
    assert data["publish_blockers"] == [
        "试用影像",
        "历史回放",
        "拍摄时间过期",
        "影像任务不在待复核状态",
        "候选尚未单独确认",
    ]
    rejected = _adopt(client, data["clues"][0]["clue_id"])
    assert rejected.status_code == 409
    assert rejected.get_json()["error"] == "clue_source_not_publishable"

    replay_job = dict(base_job)
    replay_job["job_id"] = "c7f6c6b1-d237-43fa-8ea2-b01ae48a3e8e"
    replay_job["purpose"] = "operational"
    replay_job["result"] = {"candidates": [candidate], "research_replay": {"review_origin": "scripted"}}
    jobs[replay_job["job_id"]] = replay_job
    replay = client.post("/api/manager/clues/from-vision", json={
        "job_id": replay_job["job_id"], "candidate_index": 0,
    }, headers=HEADERS)
    assert replay.status_code == 201
    replay_data = replay.get_json()["data"]
    assert replay_data["publishable"] is False
    assert "历史回放" in replay_data["publish_blockers"]


def test_delete_event_restores_clue_to_reviewing(client, monkeypatch):
    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda _text: {
        "summary": "自强大道施工", "confidence": 0.9,
        "draft": {"event_type": "construction", "road_hint": "自强大道"},
    })
    created = client.post("/api/manager/clues", json={
        "kind": "official_notice", "raw_text": "自强大道因施工临时封闭，请绕行。",
    }, headers=HEADERS)
    clue = created.get_json()["data"]["clues"][0]
    adopted = _adopt(client, clue["clue_id"])
    condition_id = adopted.get_json()["data"]["condition"]["id"]
    deleted = client.delete(f"/api/road-conditions/{condition_id}", headers=HEADERS)
    assert deleted.status_code == 200
    restored = _detail(client, clue["clue_id"])
    assert restored["status"] == "reviewing"
    assert restored["condition_ids"] == []


def test_patch_rejects_privileged_fields_and_reject_requires_reason(client):
    created = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "桂园一路",
        "description": "路面有小范围积水。", "crs": "GCJ02",
    }, headers=HEADERS)
    clue = created.get_json()["data"]["clues"][0]
    forbidden = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "trust_level": "A",
    }, headers=HEADERS)
    assert forbidden.status_code == 400
    adopted = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "status": "adopted",
    }, headers=HEADERS)
    assert adopted.status_code == 400
    missing = client.post(f"/api/manager/clues/{clue['clue_id']}/reject", json={},
                          headers=HEADERS)
    assert missing.status_code == 400
    rejected = client.post(f"/api/manager/clues/{clue['clue_id']}/reject", json={
        "reason": "现场核对后未发现积水。",
    }, headers=HEADERS)
    assert rejected.status_code == 200
    assert rejected.get_json()["data"]["clue"]["status"] == "rejected"
    ended_edit = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "summary": "修改已驳回线索",
    }, headers=HEADERS)
    assert ended_edit.status_code == 400


def test_corrupt_clue_store_returns_503(client):
    with open(road_clues._CLUES_FILE, "w", encoding="utf-8") as stream:
        stream.write("{")
    response = client.get("/api/manager/clues", headers=HEADERS)
    assert response.status_code == 503
    assert response.get_json()["error"] == "clue_store_unavailable"


def test_adopt_api_recovers_event_written_before_clue_writback(client, graph):
    lng, lat = _point_gcj(graph, 1, 2)
    created = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "自强大道",
        "coord": {"lng": lng, "lat": lat, "crs": "GCJ02"},
        "description": "路面施工，行人难以通过。", "crs": "GCJ02",
    }, headers=HEADERS)
    clue = created.get_json()["data"]["clues"][0]
    reviewed = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "status": "reviewing",
    }, headers=HEADERS)
    assert reviewed.status_code == 200
    detail = _detail(client, clue["clue_id"])
    snap = _snap(client, detail["edge_candidates"][0])
    token = "api-crash-recovery-token"
    condition = rc.add_condition(
        cond_type="construction", name="已写入但未回写",
        edge=snap, start_time=time.time() - 1, end_time=time.time() + 1800,
        action="closure", affected_modes=["walk"],
        source={"kind": "clue", "clue_ids": [clue["clue_id"]],
                "primary_clue_id": clue["clue_id"], "adoption_token": token},
    )
    rows = road_clues._load()
    for row in rows:
        if row["clue_id"] == clue["clue_id"]:
            row["adoption"] = {"token": token, "started_at": time.time()}
    road_clues._save(rows)

    response = client.post(f"/api/manager/clues/{clue['clue_id']}/adopt", json={
        "type": "construction", "name": "重试采纳",
        "action": "closure", "affected_modes": ["walk"],
        "start_time": time.time() - 1, "end_time": time.time() + 1800,
        "review_note": "模拟事件已写入但线索尚未回写后的 API 重试。",
        "lng": snap["snap_lng_gcj"], "lat": snap["snap_lat_gcj"],
        "edge_ref": {"u": snap["u"], "v": snap["v"], "key": snap["key"]},
        "binding_token": snap["binding_token"],
    }, headers=HEADERS)
    assert response.status_code == 200, response.get_json()
    data = response.get_json()["data"]
    assert data["already_adopted"] is True
    assert data["condition"]["id"] == condition["id"]
    assert len(rc.list_conditions(include_inactive=True, strict=True)) == 1


def test_concurrent_adoption_creates_one_event(client, monkeypatch):
    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda _text: {
        "summary": "自强大道施工", "confidence": 0.9,
        "draft": {"event_type": "construction", "road_hint": "自强大道"},
    })
    created = client.post("/api/manager/clues", json={
        "kind": "official_notice", "raw_text": "自强大道施工，禁止通行。",
    }, headers=HEADERS)
    clue = created.get_json()["data"]["clues"][0]

    results = []

    def adopt_once():
        local = client.application.test_client()
        response = _adopt(local, clue["clue_id"])
        results.append(response.status_code)

    threads = [threading.Thread(target=adopt_once) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(results) == [200, 201]
    assert len(rc.list_conditions(include_inactive=True, strict=True)) == 1


def test_web_clue_can_get_a_verified_candidate_on_the_map(client, graph, monkeypatch):
    monkeypatch.setattr(road_clues.registry["web"], "fetch", lambda **_kwargs: [{
        "kind": "web", "summary": "网页提到自强大道施工", "raw_text": "网页正文",
        "source_url": "https://example.org/road", "source_label": "网页检索",
        "source_tags": ["web"], "search_query": "自强大道施工",
        "draft": {"event_type": "construction"}, "edge_candidates": [],
        "confidence": 0.3,
    }])
    created = client.post("/api/manager/clues", json={
        "kind": "web", "query": "自强大道施工",
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["kind"] == "web"
    assert clue["trust_level"] == "C"
    assert clue["candidate_count"] == 0

    lng, lat = _point_gcj(graph, 1, 2)
    patched = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "candidate_point": {"lng": lng, "lat": lat},
    }, headers=HEADERS)
    assert patched.status_code == 200, patched.get_json()
    updated = patched.get_json()["data"]["clue"]
    assert updated["candidate_count"] == 1
    assert updated["edge_candidates"][0]["road_name"] == "自强大道"
    adopted = _adopt(client, clue["clue_id"])
    assert adopted.status_code == 201, adopted.get_json()

    def unavailable(**_kwargs):
        raise road_clues.ClueSourceUnavailable("provider down")

    monkeypatch.setattr(road_clues.registry["web"], "fetch", unavailable)
    failed = client.post("/api/manager/clues", json={
        "kind": "web", "query": "自强大道施工",
    }, headers=HEADERS)
    assert failed.status_code == 503
    assert failed.get_json()["error"] == "clue_source_unavailable"


def test_whu_public_notice_intake_is_review_only_and_deduplicates_by_source_url(
        client, monkeypatch):
    from api import road_clue_submission

    observed = []
    candidate = {
        "kind": "official_notice", "summary": "校园道路施工交通管控通知",
        "raw_text": (
            "武汉大学公开通知公告\n发布单位：保卫部\n\n"
            "自强大道与北环路施工临时管控，请按现场指引通行。"
        ),
        "source_url": "https://www.whu.edu.cn/info/5231/280604.htm",
        "source_label": "武汉大学公开通知公告 / 保卫部",
        "source_tags": ["whu_public_notice", "public_page", "human_review_required"],
        "reported_at": "2026-12-17T10:32:00Z",
        "valid_from": "2026-12-18T23:00:00Z", "valid_to": "2026-12-20T10:00:00Z",
        "draft": {
            "name": "校园道路施工交通管控通知",
            "road_segments": [
                {"road_hint": "自强大道"},
                {"road_hint": "北环路"},
            ],
        }, "edge_candidates": [],
        "confidence": 0.0, "need_human": True, "status": "reviewing",
    }

    def fetch_notice_candidates(*, query_keyword=None, source_url=None):
        observed.append((query_keyword, source_url))
        return [candidate]

    monkeypatch.setattr(
        road_clue_submission, "fetch_notice_candidates", fetch_notice_candidates,
    )

    first = client.post("/api/manager/clues", json={
        "kind": "whu_public_notice",
        "url": candidate["source_url"],
    }, headers=HEADERS)
    assert first.status_code == 201, first.get_json()
    clue = first.get_json()["data"]["clues"][0]
    assert clue["kind"] == "official_notice"
    assert clue["status"] == "expired"
    assert clue["need_human"] is True
    assert clue["candidate_count"] >= 2
    assert {item["road_name"] for item in clue["edge_candidates"]} == {
        "自强大道", "北环路",
    }
    assert clue["source_url"] == candidate["source_url"]
    assert "有效期已结束" in first.get_json()["data"]["message"]
    assert observed[0] == (None, candidate["source_url"])

    repeated = client.post("/api/manager/clues", json={
        "kind": "whu_public_notice",
    }, headers=HEADERS)
    assert repeated.status_code == 200, repeated.get_json()
    assert repeated.get_json()["data"]["count"] == 0
    assert "不会重复" in repeated.get_json()["data"]["message"]
    assert len(road_clues.list_clues(kind="official_notice")) == 1
    assert observed[1] == (None, None)


def test_whu_direct_notice_url_flows_through_review_adoption_and_replanning(
        client, graph, monkeypatch):
    from spatial import whu_public_notices

    now_local = datetime.now(timezone(timedelta(hours=8)))
    start_day = now_local.date()
    end_day = start_day + timedelta(days=1)
    end_date_text = f"{end_day.day}日"
    if end_day.month != start_day.month:
        end_date_text = f"{end_day.month}月{end_date_text}"
    if end_day.year != start_day.year:
        end_date_text = f"{end_day.year}年{end_date_text}"
    article_url = "https://www.whu.edu.cn/info/5231/280605.htm"
    article_html = f"""
      <meta name="ArticleTitle" content="自强大道施工交通管控通知" />
      <meta name="PubDate" content="{start_day.isoformat()}" />
      <meta name="ContentSource" content="保卫部" />
      <div class="v_news_content">
        <p>封闭路段：自强大道</p>
        <p>1.{start_day.year}年{start_day.month}月{start_day.day}日至{end_date_text}，自强大道（南门路口—图书馆路口）实行交通临时管控，除施工保障车辆外，禁止其他机动车辆通行。</p>
      </div>
    """
    fetched = []

    def fake_fetch(url, *, article, deadline_monotonic=None):
        fetched.append((url, article))
        return article_html

    monkeypatch.setattr(whu_public_notices, "_fetch_public_html", fake_fetch)

    created = client.post("/api/manager/clues", json={
        "kind": "whu_public_notice", "url": article_url,
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert fetched == [(article_url, True)]
    assert clue["source_url"] == article_url
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert clue["draft"]["road_hint"] == "自强大道"
    assert clue["draft"]["road_segments"] == [{
        "road_hint": "自强大道（南门路口—图书馆路口）",
        "start_location_hint": "南门路口",
        "end_location_hint": "图书馆路口",
    }]
    assert clue["draft"]["action"] == "closure"
    assert clue["draft"]["blocked_modes"] == ["drive"]
    assert "除施工保障车辆外" in clue["draft"]["description"]
    assert clue["draft"]["valid_from"] == clue["valid_from"]
    assert clue["draft"]["valid_to"] == clue["valid_to"]
    assert clue["candidate_count"] >= 1
    assert any(item["road_name"] == "自强大道" for item in clue["edge_candidates"])
    assert road_clues.list_clues(keyword="图书馆路口")
    assert rc.list_conditions(include_inactive=True, strict=True) == []

    route_payload = {
        "start": {"type": "coord", "name": "起点", "coordinates": {
            "lng": graph.nodes[0]["x"], "lat": graph.nodes[0]["y"]}},
        "end": {"type": "coord", "name": "终点", "coordinates": {
            "lng": graph.nodes[3]["x"], "lat": graph.nodes[3]["y"]}},
        "travel_mode": "drive", "strategy": "shortest",
    }
    baseline = client.post("/api/route", json=route_payload)
    assert baseline.status_code == 200, baseline.get_json()
    baseline_data = baseline.get_json()["data"]
    baseline_edges = {tuple(edge) for edge in baseline_data["shortest_edge_ids"]}

    adopted = _adopt(
        client, clue["clue_id"], candidate_index=1, modes=("drive",),
    )
    assert adopted.status_code == 201, adopted.get_json()
    condition = adopted.get_json()["data"]["condition"]
    closed_edges = {tuple(edge) for edge in condition["edge"]["edges"]}
    assert closed_edges & baseline_edges

    replanned = client.post("/api/route/replan", json={
        "route_state": baseline_data["route_state"],
        "change": {"refresh_road_conditions": True},
    })
    assert replanned.status_code == 200, replanned.get_json()
    replanned_data = replanned.get_json()["data"]
    replanned_edges = {tuple(edge) for edge in replanned_data["shortest_edge_ids"]}
    assert not (closed_edges & replanned_edges)
    assert replanned_data["route_verification"]["status"] == "pass"


def test_web_clue_manual_map_binding_reaches_conditional_route_tool_on_fixture_graph(
        client, graph, monkeypatch):
    """Exercise intake -> manager map snap -> production plan_route with fixture data."""
    import agents.tools as agent_tools

    monkeypatch.setattr(road_clues.registry["web"], "fetch", lambda **_kwargs: [{
        "kind": "web", "summary": "网页提及自强大道临时施工",
        "raw_text": "测试夹具：网页正文提及自强大道施工，但不能作为现场事实。",
        "source_url": "https://example.org/fixture-only",
        "source_label": "网页检索", "source_tags": ["web"],
        "search_query": "自强大道施工",
        "draft": {"source_excerpt": "自强大道施工"},
        "edge_candidates": [], "confidence": 0.3,
    }])
    created = client.post("/api/manager/clues", json={
        "kind": "web", "query": "自强大道施工",
    }, headers=HEADERS)
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["candidate_count"] == 0
    assert clue["status"] in {"pending", "reviewing"}

    # The admin supplies a deliberate map point and separately reviews the
    # extracted meaning. The arbitrary web text itself does not bind a road.
    lng, lat = _point_gcj(graph, 1, 2)
    now = datetime.now(timezone.utc)
    patch = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "candidate_point": {"lng": lng, "lat": lat},
        "draft": {
            "event_type": "construction", "road_hint": "自强大道",
            "action": "closure", "direction": "both",
            "affected_modes": ["walk"], "blocked_modes": ["walk"],
            "valid_from": (now - timedelta(minutes=1)).isoformat(),
            "valid_to": (now + timedelta(hours=1)).isoformat(),
            "evidence": ["测试夹具中由管理员复核的字段"],
        },
        "valid_from": (now - timedelta(minutes=1)).isoformat(),
        "valid_to": (now + timedelta(hours=1)).isoformat(),
    }, headers=HEADERS)
    assert patch.status_code == 200, patch.get_json()
    bound = patch.get_json()["data"]["clue"]
    assert bound["candidate_count"] == 1
    assert bound["edge_candidates"][0]["road_name"] == "自强大道"
    assert bound["condition_ids"] == []

    start_lng, start_lat = graph.nodes[0]["x"], graph.nodes[0]["y"]
    end_lng, end_lat = graph.nodes[3]["x"], graph.nodes[3]["y"]
    deadline = now + timedelta(hours=2)
    route_args = {
        "start": {"type": "coord", "name": "fixture start",
                  "coordinates": {"lng": start_lng, "lat": start_lat}},
        "end": {"type": "coord", "name": "fixture end",
                "coordinates": {"lng": end_lng, "lat": end_lat}},
        "mode": "walk", "strategy": "shortest",
    }
    ordinary, ordinary_artifact = agent_tools.execute_tool(
        "plan_route", route_args, {"_route_plan_now_epoch": now.timestamp()},
    )
    assert isinstance((ordinary_artifact or {}).get("route"), dict), ordinary
    pending_ordinary, _ = agent_tools.execute_tool("plan_route", {
        **route_args, "scene_query_keyword": "自强大道",
    }, {"query": "普通路线请求", "_route_plan_now_epoch": now.timestamp()})
    assert pending_ordinary["decision_status"] == "evidence_query_needed"
    assert pending_ordinary["next_action"]["tool"] == "collect_road_clues"
    assert pending_ordinary["decision_policy"]["decision_basis"] == "route_scene_evidence_gap"
    scenario_routes = []
    original_plan_route = agent_tools._tool_plan_route

    def record_scenario_route(args, context):
        planned, artifact = original_plan_route(args, context)
        route = (artifact or {}).get("route") if isinstance(artifact, dict) else None
        scenario_routes.append({
            "context_has_graph": bool((context or {}).get("_route_graph_snapshot")),
            "scene_keyword_absent": "scene_query_keyword" not in args,
            "result_status": (planned or {}).get("decision_status") if isinstance(planned, dict) else None,
            "result_error": (planned or {}).get("error") if isinstance(planned, dict) else None,
            "result_message": (planned or {}).get("message") if isinstance(planned, dict) else None,
            "route_present": isinstance(route, dict),
        })
        return planned, artifact

    monkeypatch.setattr(agent_tools, "_tool_plan_route", record_scenario_route)
    client.application.config["SECRET_KEY"] = "fixture-only-secret-key-32-bytes-long"
    with client.application.app_context():
        result, _artifact = agent_tools.execute_tool("plan_route", {
            **route_args,
            "scene_query_keyword": "自强大道",
            "execution_policy": {"arrival_deadline": deadline.isoformat()},
        }, {
            "query": "测试夹具路线",
            "_route_plan_now_epoch": now.timestamp(),
            "_route_proof_identity": {
                "database_url": "postgresql://isolated-fixture-only",
                "owner_id": "web-clue-fixture-user",
            },
        })

    assert result.get("decision_status") == "conditional_policy_ready", {
        "reason": result.get("reason"), "scenario_routes": [
            {"context_has_graph": item["context_has_graph"],
             "scene_keyword_absent": item["scene_keyword_absent"],
             "route_present": item["route_present"],
             "result_status": item["result_status"],
             "result_error": item["result_error"],
             "result_message": item["result_message"]}
            for item in scenario_routes
        ],
    }
    assert result["conditional_execution_policy"]["evidence_basis"]["status"] == "unverified_hypothesis"
    assert result["conditional_execution_policy"]["evidence_basis"]["automatic_route_effect"] is False
    assert bound["clue_id"] in result["conditional_execution_policy"]["evidence_basis"]["clue_ids"]
    assert len(scenario_routes) == 3
    assert all(item["context_has_graph"] and item["scene_keyword_absent"]
               and item["route_present"] for item in scenario_routes)
    assert set(result["conditional_execution_policy"]["route_options"]) == {
        "现场确认可以通行", "现场确认需要绕行", "仍未确认（保底路线）",
    }
    assert road_clues.get_clue(bound["clue_id"])["condition_ids"] == []


def test_official_notice_screenshots_use_the_configured_image_channel(client, monkeypatch):
    import config
    from spatial import road_clues as clue_module

    unavailable = client.post("/api/manager/clues", json={
        "kind": "official_notice", "image_base64": "AAAA",
    }, headers=HEADERS)
    assert unavailable.status_code == 400
    assert unavailable.get_json()["error"] == "invalid_image"

    local_ref = client.post("/api/manager/clues", json={
        "kind": "official_notice", "media_ref": "/tmp/notice.png",
    }, headers=HEADERS)
    assert local_ref.status_code == 400
    assert local_ref.get_json()["error"] == "image_extraction_unavailable"

    invalid_url = client.post("/api/manager/clues", json={
        "kind": "official_notice", "raw_text": "通知：自强大道施工，禁止通行。",
        "source_url": "javascript:alert(1)",
    }, headers=HEADERS)
    assert invalid_url.status_code == 400
    assert invalid_url.get_json()["error"] == "invalid_source_url"

    monkeypatch.setattr(config, "NOTICE_VISION_ENABLED", True)
    monkeypatch.setattr(
        clue_module, "extract_notice_draft_from_image",
        lambda ref: {"summary": "截图识别：自强大道施工",
                     "confidence": 0.72,
                     "draft": {"event_type": "construction", "road_hint": "自强大道",
                               "action": "closure", "affected_modes": ["walk"]}},
    )
    extracted = client.post("/api/manager/clues", json={
        "kind": "official_notice", "image_url": "https://example.org/notice.png",
    }, headers=HEADERS)
    assert extracted.status_code == 201, extracted.get_json()
    clue = extracted.get_json()["data"]["clues"][0]
    assert clue["status"] == "reviewing"
    assert clue["raw_text"] == ""
    assert "screenshot_extracted" in clue["source_tags"]
    assert clue["draft"]["road_hint"] == "自强大道"
    assert clue["condition_ids"] == []


def test_official_notice_manual_entry_still_works_without_an_image_channel(client):
    screenshot = client.post("/api/manager/clues", json={
        "kind": "official_notice", "manual": True,
        "media_ref": "https://example.org/notice.png",
        "summary": "通知截图待人工核对",
        "draft": {"event_type": "construction", "road_hint": "自强大道"},
    }, headers=HEADERS)
    assert screenshot.status_code == 201, screenshot.get_json()
    screenshot_clue = screenshot.get_json()["data"]["clues"][0]
    assert screenshot_clue["status"] == "reviewing"
    assert screenshot_clue["raw_text"] == ""
    assert screenshot_clue["media_ref"] == "https://example.org/notice.png"
    assert "screenshot_reference" in screenshot_clue["source_tags"]

    manual = client.post("/api/manager/clues", json={
        "kind": "official_notice", "manual": True,
        "raw_text": "通知：自强大道施工，禁止通行，请师生绕行。",
        "summary": "自强大道施工（人工补录）",
        "draft": {"event_type": "construction", "road_hint": "自强大道"},
    }, headers=HEADERS)
    assert manual.status_code == 201, manual.get_json()
    clue = manual.get_json()["data"]["clues"][0]
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert clue["raw_text"].startswith("通知")
    assert clue["source_url"] is None


def _notice_image_data_url():
    import base64
    from io import BytesIO
    from PIL import Image

    stream = BytesIO()
    Image.new("RGB", (320, 120), "white").save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii"), stream.getvalue()


def test_local_notice_image_ocr_is_saved_as_review_only_evidence(client, monkeypatch, tmp_path):
    import config
    from spatial import notice_ocr

    data_url, image_bytes = _notice_image_data_url()
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(notice_ocr, "recognize_notice_pixels", lambda _pixels: notice_ocr.NoticeOCRResult(
        text="自强大道施工通知\n2026年12月21日8时至18时封闭",
        lines=("自强大道施工通知", "2026年12月21日8时至18时封闭"),
        scores=(0.99, 0.97),
    ))
    monkeypatch.setattr(road_clues, "extract_notice_draft", lambda text: {
        "summary": "自强大道施工通知", "confidence": 0.94,
        "draft": {"event_type": "construction", "road_hint": "自强大道",
                  "action": "closure", "affected_modes": ["walk"]},
    })

    response = client.post("/api/manager/clues", json={
        "kind": "official_notice", "image_base64": data_url,
    }, headers=HEADERS)

    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert clue["raw_text"] == "自强大道施工通知\n2026年12月21日8时至18时封闭"
    assert {"local_ocr", "human_review_required"}.issubset(set(clue["source_tags"]))
    assert clue["media_ref"].startswith("/api/manager/clue-media/")
    assert clue["condition_ids"] == []
    assert rc.list_conditions(strict=True) == []

    forbidden = client.get(clue["media_ref"])
    assert forbidden.status_code == 401
    media = client.get(clue["media_ref"], headers=HEADERS)
    assert media.status_code == 200
    assert media.mimetype == "image/png"
    assert media.data == image_bytes
    assert media.headers["Cache-Control"].startswith("private")


def test_notice_image_request_limit_allows_base64_payload_without_raising_global_api_limit(
    client, monkeypatch,
):
    import json

    import api.routes as routes

    client.application.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    monkeypatch.setattr(road_clues.registry["official_notice"], "fetch", lambda **_kwargs: [])
    monkeypatch.setattr(routes, "_notice_edge_candidates", lambda *_args: [])
    monkeypatch.setattr(routes, "_create_clues", lambda *_args: [])

    accepted_payload = json.dumps({
        "kind": "official_notice", "raw_text": "通知",
        "padding": "x" * (1024 * 1024 + 64 * 1024),
    }).encode("utf-8")
    assert 1024 * 1024 < len(accepted_payload) < routes.config.NOTICE_IMAGE_REQUEST_MAX_BYTES
    accepted = client.post(
        "/api/manager/clues", data=accepted_payload,
        content_type="application/json", headers=HEADERS,
    )
    assert accepted.status_code == 201, accepted.get_json()
    assert client.application.config["MAX_CONTENT_LENGTH"] == 1024 * 1024

    oversized_payload = json.dumps({
        "kind": "official_notice", "raw_text": "通知",
        "padding": "x" * routes.config.NOTICE_IMAGE_REQUEST_MAX_BYTES,
    }).encode("utf-8")
    oversized = client.post(
        "/api/manager/clues", data=oversized_payload,
        content_type="application/json", headers=HEADERS,
    )
    assert oversized.status_code == 413


def test_local_notice_ocr_keeps_text_for_manual_review_when_text_model_is_unavailable(
    client, monkeypatch, tmp_path,
):
    import config
    from spatial import notice_ocr

    data_url, _image_bytes = _notice_image_data_url()
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(notice_ocr, "recognize_notice_pixels", lambda _pixels: notice_ocr.NoticeOCRResult(
        text="珞珈山路活动期间步行通道临时封闭",
        lines=("珞珈山路活动期间步行通道临时封闭",), scores=(0.93,),
    ))
    monkeypatch.setattr(
        road_clues, "extract_notice_draft",
        lambda _text: (_ for _ in ()).throw(road_clues.ClueExtractionError("text model offline")),
    )

    response = client.post("/api/manager/clues", json={
        "kind": "official_notice", "image_base64": data_url,
    }, headers=HEADERS)

    assert response.status_code == 201, response.get_json()
    clue = response.get_json()["data"]["clues"][0]
    assert clue["status"] == "reviewing"
    assert clue["need_human"] is True
    assert clue["raw_text"] == "珞珈山路活动期间步行通道临时封闭"
    assert clue["draft"]["road_hint"] == ""
    assert clue["condition_ids"] == []


def test_local_notice_ocr_with_no_text_does_not_create_a_clue(client, monkeypatch):
    from spatial import notice_ocr

    data_url, _image_bytes = _notice_image_data_url()
    monkeypatch.setattr(notice_ocr, "recognize_notice_pixels", lambda _pixels: notice_ocr.NoticeOCRResult(
        text="", lines=(), scores=(),
    ))

    response = client.post("/api/manager/clues", json={
        "kind": "official_notice", "image_base64": data_url,
    }, headers=HEADERS)

    assert response.status_code == 422
    assert response.get_json()["error"] == "notice_ocr_empty"
    assert road_clues.list_clues(kind="official_notice") == []


def test_session_auth_csrf_and_privileged_patch_fields(client, graph):
    login = client.post("/api/admin/login", json={"password": "test-pw-123"})
    assert login.status_code == 200
    csrf = login.get_json()["data"]["csrf_token"]
    assert client.get("/api/manager/clues").status_code == 200

    created = client.post("/api/manager/clues", json={
        "kind": "ugc_report", "place": "自强大道",
        "description": "现场看到路面施工。", "crs": "GCJ02",
        "trust_level": "A",
    }, headers={"X-CSRF-Token": csrf})
    assert created.status_code == 201, created.get_json()
    clue = created.get_json()["data"]["clues"][0]
    assert clue["trust_level"] == "B"

    no_csrf = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "summary": "改摘要",
    })
    assert no_csrf.status_code == 403

    for forbidden in ("condition_ids", "confidence", "trust_level", "kind"):
        response = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
            forbidden: [] if forbidden == "condition_ids" else 0.9,
        }, headers={"X-CSRF-Token": csrf})
        assert response.status_code == 400, (forbidden, response.get_json())

    too_long = client.patch(f"/api/manager/clues/{clue['clue_id']}", json={
        "summary": "长" * 61,
    }, headers={"X-CSRF-Token": csrf})
    assert too_long.status_code == 400


def test_expired_clue_is_not_adoptable(client, graph):
    clue = road_clues.create_clue({
        "kind": "ugc_report", "summary": "已过期施工",
        "valid_from": time.time() - 7200, "valid_to": time.time() - 3600,
        "draft": {"event_type": "construction"},
        "edge_candidates": [{
            "u": 1, "v": 2, "key": 0, "road_name": "自强大道", "distance_m": 1.0,
        }],
    }, actor="test")
    assert road_clues.get_clue(clue["clue_id"])["status"] == "expired"
    lng, lat = _point_gcj(graph, 1, 2)
    snap_response = client.get("/api/road-conditions/snap", query_string={
        "lng": lng, "lat": lat, "u": 1, "v": 2, "key": 0,
    }, headers=HEADERS)
    assert snap_response.status_code == 200
    snap = snap_response.get_json()["data"]["snap"]
    response = client.post(f"/api/manager/clues/{clue['clue_id']}/adopt", json={
        "type": "construction", "name": "过期线索",
        "action": "closure", "affected_modes": ["walk"],
        "start_time": time.time() - 1, "end_time": time.time() + 1800,
        "review_note": "核对后尝试采纳一条已经过期的线索。",
        "lng": snap["snap_lng_gcj"], "lat": snap["snap_lat_gcj"],
        "edge_ref": {"u": snap["u"], "v": snap["v"], "key": snap["key"]},
        "binding_token": snap["binding_token"],
    }, headers=HEADERS)
    assert response.status_code == 400
