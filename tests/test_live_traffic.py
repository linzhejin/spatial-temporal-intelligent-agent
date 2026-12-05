import io
import json
from urllib.parse import parse_qs, urlparse

import networkx as nx
from shapely.geometry import LineString

import config
from spatial import live_traffic
from spatial.coord_transform import wgs84_to_gcj02
from spatial.road_conditions import apply_conditions_to_graph


def _provider_payload(*, status=3, angle=0, name="示例路", speed=8):
    first = wgs84_to_gcj02(114.3600, 30.5300)
    last = wgs84_to_gcj02(114.3610, 30.5300)
    polyline = f"{first[0]},{first[1]};{last[0]},{last[1]}"
    return {
        "status": "1",
        "trafficinfo": {
            "description": "局部路况",
            "evaluation": {"status": 2, "expedite": "40", "congested": "30"},
            "roads": [{
                "name": name, "status": status, "direction": "由西向东",
                "angle": angle, "speed": speed, "polyline": polyline,
            }],
        },
    }


def _graph_with_named_two_way_road():
    graph = nx.MultiDiGraph()
    first = (114.3600, 30.5300)
    last = (114.3610, 30.5300)
    graph.add_node(1, x=first[0], y=first[1])
    graph.add_node(2, x=last[0], y=last[1])
    graph.add_edge(1, 2, key=0, name="示例路", geometry=LineString([first, last]), length=96)
    graph.add_edge(2, 1, key=0, name="示例路", geometry=LineString([last, first]), length=96)
    return graph


def test_provider_request_is_cached_and_never_leaks_key(monkeypatch, tmp_path):
    now = [1_800_000_000.0]
    calls = []
    payload = _provider_payload()
    monkeypatch.setattr(config, "AMAP_WEB_KEY", "sensitive-test-key")
    monkeypatch.setattr(config, "AMAP_TRAFFIC_ENABLED", True)
    monkeypatch.setattr(config, "AMAP_TRAFFIC_CACHE_PATH", str(tmp_path / "traffic.json"))
    monkeypatch.setattr(config, "AMAP_TRAFFIC_CACHE_TTL_SECONDS", 60)
    monkeypatch.setattr(config, "AMAP_TRAFFIC_STALE_MAX_SECONDS", 300)
    monkeypatch.setattr(live_traffic.time, "time", lambda: now[0])

    def open_url(request, timeout):
        calls.append((request.full_url, timeout))
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(live_traffic.urllib.request, "urlopen", open_url)

    first = live_traffic.fetch_live_traffic()
    second = live_traffic.fetch_live_traffic()

    assert first["status"] == "ok"
    assert first["freshness"] == "fresh"
    assert second["fetched_at"] == first["fetched_at"]
    assert len(calls) == 1
    query = parse_qs(urlparse(calls[0][0]).query)
    assert query["extensions"] == ["all"]
    assert query["level"] == ["5"]
    assert "sensitive-test-key" not in json.dumps(
        live_traffic.public_snapshot(first), ensure_ascii=False,
    )


def test_provider_failure_exposes_stale_timestamp_but_no_route_conditions(monkeypatch, tmp_path):
    now = [1_800_000_000.0]
    payload = _provider_payload()
    monkeypatch.setattr(config, "AMAP_WEB_KEY", "test-key")
    monkeypatch.setattr(config, "AMAP_TRAFFIC_ENABLED", True)
    monkeypatch.setattr(config, "AMAP_TRAFFIC_CACHE_PATH", str(tmp_path / "traffic.json"))
    monkeypatch.setattr(config, "AMAP_TRAFFIC_CACHE_TTL_SECONDS", 30)
    monkeypatch.setattr(config, "AMAP_TRAFFIC_STALE_MAX_SECONDS", 300)
    monkeypatch.setattr(live_traffic.time, "time", lambda: now[0])
    monkeypatch.setattr(
        live_traffic.urllib.request, "urlopen",
        lambda *_args, **_kwargs: io.BytesIO(json.dumps(payload).encode("utf-8")),
    )
    fresh = live_traffic.fetch_live_traffic()
    now[0] += 45
    monkeypatch.setattr(
        live_traffic.urllib.request, "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("secret-bearing URL omitted")),
    )

    stale = live_traffic.fetch_live_traffic()
    graph = _graph_with_named_two_way_road()
    matched = live_traffic.match_traffic_roads(
        graph, stale["roads"], fetched_at_epoch=stale["fetched_at_epoch"],
        freshness=stale["freshness"],
    )

    assert fresh["freshness"] == "fresh"
    assert stale["status"] == "stale"
    assert stale["fetched_at"] == fresh["fetched_at"]
    assert matched["conditions"] == []
    assert matched["unmatched_road_count"] == 1


def test_name_geometry_and_heading_match_only_the_live_drive_direction():
    graph = _graph_with_named_two_way_road()
    road = live_traffic._normalize_provider_response(
        _provider_payload(), 1_800_000_000.0,
    )["roads"][0]

    matched = live_traffic.match_traffic_roads(
        graph, [road], fetched_at_epoch=1_800_000_000.0,
    )

    assert matched["matched_road_count"] == 1
    assert matched["matched_edge_count"] == 1
    assert matched["conditions_count"] == 1
    condition = matched["conditions"][0]
    assert condition["edge"]["directed_edges"] == [[1, 2, 0]]
    updated, penalties, closed, applied = apply_conditions_to_graph(
        graph, [condition], "drive", strict=True,
    )
    assert updated is graph
    assert penalties == {(1, 2, 0): condition["cost_multiplier"]}
    assert closed == set()
    assert applied == 1

    reverse_road = live_traffic._normalize_provider_response(
        _provider_payload(angle=180), 1_800_000_000.0,
    )["roads"][0]
    reverse = live_traffic.match_traffic_roads(graph, [reverse_road])
    assert reverse["conditions"][0]["edge"]["directed_edges"] == [[2, 1, 0]]


def test_name_mismatch_does_not_bind_by_geometry_alone():
    graph = _graph_with_named_two_way_road()
    road = live_traffic._normalize_provider_response(
        _provider_payload(name="另一条路"), 1_800_000_000.0,
    )["roads"][0]

    matched = live_traffic.match_traffic_roads(graph, [road])

    assert matched["matched_road_count"] == 0
    assert matched["conditions"] == []


def test_geometry_mismatch_does_not_bind_even_when_name_matches():
    graph = _graph_with_named_two_way_road()
    road = live_traffic._normalize_provider_response(
        _provider_payload(), 1_800_000_000.0,
    )["roads"][0]
    points = live_traffic.parse_polyline(road["polyline"])
    road["polyline"] = ";".join(f"{lng:.7f},{lat + 0.001:.7f}" for lng, lat in points)

    matched = live_traffic.match_traffic_roads(graph, [road])

    assert matched["matched_road_count"] == 0
    assert matched["conditions"] == []


def test_drive_route_context_adds_fresh_provider_effects_only(monkeypatch):
    from agents import tools

    graph = _graph_with_named_two_way_road()
    snapshot = live_traffic._normalize_provider_response(
        _provider_payload(), 1_800_000_000.0,
    )
    snapshot.update({
        "status": "ok", "source_label": live_traffic.SOURCE_LABEL,
        "freshness": "fresh", "age_seconds": 0, "roads_count": 1,
        "coverage_note": "partial coverage",
    })
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)
    monkeypatch.setattr(tools, "list_conditions", lambda **_kwargs: [])
    monkeypatch.setattr(tools, "_weather_snapshot", lambda: None)
    monkeypatch.setattr(live_traffic, "fetch_live_traffic", lambda: snapshot)

    context, error = tools._prepare_route_context({}, route_modes="drive")

    assert error is None
    assert context["_route_live_traffic_summary"]["status"] == "ok"
    assert context["_route_live_traffic_summary"]["slowdown_segments_available"] == 1
    assert len(context["_route_conditions_snapshot"]) == 1
    assert context["_route_conditions_snapshot"][0]["direction"] == "provider"


def test_drive_route_context_does_not_apply_stale_provider_snapshot(monkeypatch):
    from agents import tools

    graph = _graph_with_named_two_way_road()
    snapshot = live_traffic._normalize_provider_response(
        _provider_payload(), 1_800_000_000.0,
    )
    snapshot.update({
        "status": "stale", "source_label": live_traffic.SOURCE_LABEL,
        "freshness": "stale", "age_seconds": 45, "roads_count": 1,
        "coverage_note": "stale traffic",
    })
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)
    monkeypatch.setattr(tools, "list_conditions", lambda **_kwargs: [])
    monkeypatch.setattr(tools, "_weather_snapshot", lambda: None)
    monkeypatch.setattr(live_traffic, "fetch_live_traffic", lambda: snapshot)

    context, error = tools._prepare_route_context({}, route_modes="drive")

    assert error is None
    assert context["_route_live_traffic_summary"]["status"] == "stale"
    assert context["_route_conditions_snapshot"] == []


def test_agent_tool_returns_source_time_and_safe_traffic_summary(monkeypatch):
    from agents import tools

    graph = _graph_with_named_two_way_road()
    snapshot = live_traffic._normalize_provider_response(
        _provider_payload(), 1_800_000_000.0,
    )
    snapshot.update({
        "status": "ok", "source": "amap_traffic_situation",
        "source_label": live_traffic.SOURCE_LABEL, "freshness": "fresh",
        "age_seconds": 0, "roads_count": 1, "status_counts": {"拥堵": 1},
        "coverage_note": "未返回不代表畅通",
    })
    monkeypatch.setattr(live_traffic, "fetch_live_traffic", lambda: snapshot)
    monkeypatch.setattr(tools, "_ensure_graph", lambda: graph)

    result, artifact = tools.execute_tool("get_live_traffic", {"limit": 5})

    schema_names = {item["function"]["name"] for item in tools.TOOL_SCHEMAS}
    assert "get_live_traffic" in schema_names
    assert artifact is None
    assert result["source_label"] == live_traffic.SOURCE_LABEL
    assert result["fetched_at"] == snapshot["fetched_at"]
    assert result["roads"][0]["status"] == "拥堵"
    assert result["roads"][0]["matched_edge_count"] == 1
    assert "polyline" not in json.dumps(result, ensure_ascii=False)
