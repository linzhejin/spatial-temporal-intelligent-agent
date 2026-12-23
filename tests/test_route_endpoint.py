from api.route_endpoint import resolve_route_endpoint


def _resolver(**overrides):
    calls = {"nearest": [], "access": [], "poi": [], "mode": []}
    dependencies = {
        "get_poi": lambda name: calls["poi"].append(name) or {"name": name},
        "navigation_wgs": lambda poi, mode: calls["mode"].append(mode) or (114.36, 30.53),
        "get_nearest_node": lambda _graph, lng, lat: calls["nearest"].append((lng, lat)) or 7,
        "record_access": lambda label, name, node, lng, lat: (
            calls["access"].append((label, name, node, lng, lat)) or None
        ),
        "make_error": lambda code, message, status: {
            "error": code, "message": message, "status": status,
        },
    }
    dependencies.update(overrides)
    return dependencies, calls


def test_coordinate_endpoint_is_validated_snapped_and_recorded():
    dependencies, calls = _resolver()

    result = resolve_route_endpoint(
        {"type": "coord", "coordinates": {"lng": 114.36, "lat": 30.53}},
        "起点", object(), "walk", **dependencies,
    )

    assert result == (7, "起点", None, None)
    assert calls["nearest"] == [(114.36, 30.53)]
    assert calls["access"] == [("起点", "起点", 7, 114.36, 30.53)]
    assert calls["poi"] == []


def test_invalid_coordinate_does_not_snap_or_record_access():
    dependencies, calls = _resolver()

    result = resolve_route_endpoint(
        {"type": "coord", "coordinates": {"lng": 181, "lat": 30.53}},
        "终点", object(), "walk", **dependencies,
    )

    assert result[0:3] == (None, None, None)
    assert result[3]["error"] == "invalid_coordinates"
    assert result[3]["status"] == 400
    assert calls["nearest"] == []
    assert calls["access"] == []


def test_poi_endpoint_uses_mode_specific_navigation_coordinates():
    dependencies, calls = _resolver()

    result = resolve_route_endpoint(
        {"name": "樱顶"}, "起点", object(), "bike", **dependencies,
    )

    assert result == (7, "樱顶", {"name": "樱顶"}, None)
    assert calls["poi"] == ["樱顶"]
    assert calls["mode"] == ["bike"]
    assert calls["nearest"] == [(114.36, 30.53)]


def test_missing_poi_returns_existing_not_found_response():
    dependencies, calls = _resolver(get_poi=lambda _name: None)

    result = resolve_route_endpoint(
        {"name": "不存在的地点"}, "终点", object(), "walk", **dependencies,
    )

    assert result[0:3] == (None, None, None)
    assert result[3]["error"] == "poi_not_found"
    assert result[3]["status"] == 404
    assert calls["nearest"] == []
