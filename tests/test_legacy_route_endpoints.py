from __future__ import annotations

from api.legacy_route_endpoints import (
    LegacyChatEndpointDependencies,
    resolve_legacy_chat_endpoints,
)


def _dependencies(**overrides):
    values = {
        "find_poi_ambiguous": lambda name: ({"name": name}, []),
        "generate_poi_guidance": lambda query, name, alternatives: f"未找到{name}",
        "mode_filtered_graph": lambda graph, _mode: (graph, "ok", 1.0),
        "endpoint_to_wgs": lambda ref, poi, mode: (
            ref.get("coordinates", {}).get("lng", 114.3 if poi["name"] == "起点" else 114.4),
            ref.get("coordinates", {}).get("lat", 30.5),
        ),
        "haversine": lambda *_coords: 100.0,
        "get_nearest_node": lambda _graph, lng, lat: round(lng * 100 + lat),
        "route_endpoint_access": lambda _graph, node, lng, lat, label: (
            {"node": node, "point": (lng, lat)}, None,
        ),
        "ok_response": lambda payload: (payload, 200),
        "error_response": lambda code, message, status: ({"error": code, "message": message}, status),
    }
    values.update(overrides)
    return LegacyChatEndpointDependencies(**values)


def _resolve(start=None, end=None, **overrides):
    return resolve_legacy_chat_endpoints(
        start or {"name": "起点", "type": "poi"},
        end or {"name": "终点", "type": "poi"},
        "去终点",
        object(),
        "walk",
        dependencies=_dependencies(**overrides),
    )


def test_legacy_chat_endpoint_resolution_returns_nodes_and_access_evidence():
    result = _resolve()

    assert result.response is None
    assert result.endpoints["end_poi"] == {"name": "终点"}
    assert result.endpoints["endpoint_access"]["start"]["name"] == "起点"
    assert result.endpoints["endpoint_access"]["end"]["name"] == "终点"


def test_legacy_chat_endpoint_resolution_keeps_coordinate_start_out_of_poi_lookup():
    lookups = []

    def find_poi(name):
        lookups.append(name)
        return {"name": name}, []

    result = _resolve(
        start={"name": "我的位置", "type": "coord", "coordinates": {"lng": 114.3, "lat": 30.5}},
        find_poi_ambiguous=find_poi,
    )

    assert result.response is None
    assert lookups == ["终点"]


def test_legacy_chat_endpoint_resolution_returns_clarification_for_missing_poi():
    stages = []

    result = _resolve(
        find_poi_ambiguous=lambda name: (
            stages.append(f"poi:{name}") or (None, [{"name": "候选"}])
        ),
        generate_poi_guidance=lambda query, name, alternatives: f"请确认{name}:{len(alternatives)}",
        mode_filtered_graph=lambda *_args: stages.append("mode") or (None, "ok", 0.0),
    )

    assert result.endpoints is None
    assert result.response[0] == {
        "task_type": "unknown",
        "message": "请确认起点:1",
        "start": {"name": "起点", "type": "poi"},
        "end": {"name": "终点", "type": "poi"},
        "ambiguity": "请指定起点",
        "example_queries": ["从牌坊出发"],
    }
    assert stages == ["poi:起点"]


def test_legacy_chat_endpoint_resolution_rejects_invalid_coordinate_range():
    result = _resolve(
        endpoint_to_wgs=lambda ref, _poi, _mode: (181.0, 30.5),
    )

    assert result.endpoints is None
    assert result.response == ({"error": "invalid_coordinates", "message": "起点或终点坐标无效"}, 400)


def test_legacy_chat_endpoint_resolution_rejects_nearby_coordinate_endpoints():
    result = _resolve(
        start={"name": "A", "type": "coord", "coordinates": {"lng": 114.3, "lat": 30.5}},
        end={"name": "B", "type": "coord", "coordinates": {"lng": 114.30001, "lat": 30.5}},
        haversine=lambda *_coords: 4.0,
    )

    assert result.endpoints is None
    assert result.response[0]["error"] == "same_poi"


def test_legacy_chat_endpoint_resolution_keeps_nearest_node_error_response():
    def fail_at_end(_graph, lng, _lat):
        if lng > 114.35:
            raise RuntimeError("snap failed")
        return 1

    result = _resolve(get_nearest_node=fail_at_end)

    assert result.endpoints is None
    assert result.response == ({
        "error": "nearest_node_failed",
        "message": "终点最近节点查找失败: snap failed",
    }, 500)


def test_legacy_chat_endpoint_resolution_returns_access_error_unchanged():
    access_error = ({"error": "endpoint_access_unknown"}, 503)

    def access(_graph, _node, _lng, _lat, label):
        return (None, access_error if label == "起点" else None)

    result = _resolve(route_endpoint_access=access)

    assert result.endpoints is None
    assert result.response is access_error
