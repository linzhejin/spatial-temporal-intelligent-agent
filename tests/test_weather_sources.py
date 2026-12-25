"""Offline provider fusion and real route impact tests."""

import json
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse, parse_qs

import networkx as nx
import pytest

from spatial import weather
from spatial.routing import compute_route


def _amap(description="晴", temperature=20):
    report = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "weather": description, "temperature": temperature, "humidity": "60",
        "winddirection": "北", "windpower": "≤3", "reporttime": report,
    }


def _open_record(code=3, *, rain=0, snowfall=0, temperature=5.6):
    model_time = datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat(timespec="minutes")
    return {
        "provider": weather.OPEN_METEO_SOURCE, "status": "ok",
        "data_type": "current_weather_model_estimate",
        "model_valid_time": model_time, "fetched_at": datetime.now(timezone.utc).isoformat(),
        "grid_center_wgs84": {"latitude": 30.544815, "longitude": 114.35294},
        "interval_seconds": 900,
        "values": {"temperature_2m": temperature, "precipitation": rain,
                   "rain": rain, "snowfall": snowfall, "weather_code": code},
        "units": {"temperature_2m": "°C", "precipitation": "mm", "rain": "mm",
                  "snowfall": "cm", "weather_code": "wmo code"},
        "source_independence_status": "unknown",
    }


def _fetch_result(record, status="ok"):
    return {"provider": weather.OPEN_METEO_SOURCE, "status": status,
            "data": record, "cache": "fixture", "age_seconds": 0}


def test_open_meteo_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("OPEN_METEO_WEATHER_ENABLED", raising=False)
    monkeypatch.setattr(weather.urllib.request, "urlopen",
                        lambda *_args, **_kwargs: pytest.fail("network must stay disabled"))
    assert weather.fetch_open_meteo_current(30.5365, 114.3630)["status"] == "disabled"


def test_open_meteo_fetch_is_fixed_host_bounded_and_preserves_grid_and_units(monkeypatch):
    monkeypatch.setenv("OPEN_METEO_WEATHER_ENABLED", "true")
    weather._open_meteo_cache.clear()
    payload = {
        "latitude": 30.544815, "longitude": 114.35294,
        "current": {"time": "2026-12-24T12:00", "interval": 900,
                    "temperature_2m": 5.6, "precipitation": 0, "rain": 0,
                    "snowfall": 0, "weather_code": 3},
        "current_units": {"temperature_2m": "°C", "precipitation": "mm",
                          "rain": "mm", "snowfall": "cm", "weather_code": "wmo code"},
    }
    calls = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size):
            assert size <= weather._OPEN_METEO_MAX_BYTES + 1
            return json.dumps(payload).encode()

    def fake_open(request, *, timeout):
        calls.append((request.full_url, timeout))
        return Response()

    monkeypatch.setattr(weather.urllib.request, "urlopen", fake_open)
    result = weather.fetch_open_meteo_current(30.5365, 114.3630)
    parsed = urlparse(calls[0][0])
    assert parsed.scheme == "https" and parsed.netloc == "api.open-meteo.com"
    assert calls[0][1] == weather._OPEN_METEO_TIMEOUT_S
    assert parse_qs(parsed.query)["timezone"] == ["UTC"]
    assert result["data"]["grid_center_wgs84"] == {
        "latitude": 30.544815, "longitude": 114.35294,
    }
    assert result["data"]["model_valid_time"] == "2026-12-24T12:00"
    assert result["data"]["values"]["weather_code"] == 3
    assert result["data"]["units"]["temperature_2m"] == "°C"


def test_open_meteo_coordinate_cache_uses_normalized_key(monkeypatch):
    monkeypatch.setenv("OPEN_METEO_WEATHER_ENABLED", "1")
    weather._open_meteo_cache.clear()
    record = _open_record()
    monkeypatch.setattr(weather.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("cache miss"))
    key = (round(30.5365, 2), round(114.3630, 2))
    weather._open_meteo_cache[key] = {"data": record, "cached_monotonic": weather.time.monotonic()}
    assert weather.fetch_open_meteo_current(30.5365, 114.3630)["cache"] == "hit"


@pytest.mark.parametrize("code", [51, 56, 61, 66, 71, 77, 80, 86, 95, 96, 99])
def test_wmo_rain_snow_freezing_and_thunder_codes_are_wet_risk(code):
    assert weather._open_meteo_wet_risk(_open_record(code))


def test_overcast_code_is_not_rain_or_snow():
    assert not weather._open_meteo_wet_risk(_open_record(3))
    assert weather._open_meteo_description(_open_record(3)) == "阴"


def test_expired_open_meteo_model_is_not_used_for_route_impact(monkeypatch):
    monkeypatch.setattr(weather, "fetch_weather_live", lambda: _amap("晴", 20))
    monkeypatch.setattr(weather, "fetch_open_meteo_current", lambda *_a, **_k: _fetch_result(
        {**_open_record(61, rain=1), "model_valid_time": "2020-01-01T00:00"},
    ))
    snap = weather.fetch_weather_snapshot()
    assert snap["providers"]["open_meteo"]["status"] == "stale"
    assert snap["route_impact"]["source_disagreement"] is False
    assert snap["route_impact"]["slippery_slope_cost_applied"] is False


def test_conflicting_sources_preserve_both_and_apply_conservative_slope_cost(monkeypatch):
    record = _open_record(61, rain=0.2)
    monkeypatch.setattr(weather, "fetch_weather_live", lambda: _amap("晴", 20))
    monkeypatch.setattr(weather, "fetch_open_meteo_current", lambda *_a, **_k: _fetch_result(record))
    snap = weather.fetch_weather_snapshot()
    assert snap["providers"]["amap"]["values"]["weather"] == "晴"
    assert snap["providers"]["open_meteo"]["data"]["values"]["weather_code"] == 61
    assert snap["providers"]["open_meteo"]["data"]["source_independence_status"] == "unknown"
    assert snap["route_impact"]["source_disagreement"] is True
    assert snap["route_impact"]["slippery_slope_cost_applied"] is True
    assert weather.weather_slope_penalty(snap["live"]) == {5: 2.5, 4: 1.5}
    assert "来源对降水风险判断不一致" in snap["impact"]["advice"]


def test_non_risk_temperature_difference_keeps_provider_values_and_uses_amap(monkeypatch):
    monkeypatch.setattr(weather, "fetch_weather_live", lambda: _amap("晴", 20))
    monkeypatch.setattr(weather, "fetch_open_meteo_current",
                        lambda *_a, **_k: _fetch_result(_open_record(3, temperature=5.6)))
    snap = weather.fetch_weather_snapshot()
    assert snap["providers"]["amap"]["values"]["temperature"] == 20
    assert snap["providers"]["open_meteo"]["data"]["values"]["temperature_2m"] == 5.6
    assert snap["live"]["temperature"] == 20
    assert snap["route_impact"]["source_disagreement"] is False


@pytest.mark.parametrize("failure", ["open_meteo", "amap", "both"])
def test_unavailable_provider_falls_back_without_inventing_open_status(monkeypatch, failure):
    record = _open_record(3)
    monkeypatch.setattr(weather, "fetch_weather_live",
                        lambda: None if failure in {"amap", "both"} else _amap())
    monkeypatch.setattr(weather, "fetch_open_meteo_current", lambda *_a, **_k: (
        {"status": "unavailable", "provider": weather.OPEN_METEO_SOURCE}
        if failure in {"open_meteo", "both"} else _fetch_result(record)
    ))
    snap = weather.fetch_weather_snapshot()
    if failure == "both":
        assert snap is None
    else:
        assert snap is not None
        assert snap["route_impact"]["road_closure_inferred"] is False


def test_real_route_result_changes_only_when_model_reports_wet_risk(monkeypatch):
    graph = nx.MultiDiGraph()
    for node in (1, 2, 4):
        graph.add_node(node, x=114.360, y=30.535)
    graph.add_edge(1, 4, length=100.0, slope_level=5, scenery_level=1)
    graph.add_edge(1, 2, length=80.0, slope_level=2, scenery_level=5)
    graph.add_edge(2, 4, length=80.0, slope_level=2, scenery_level=5)
    monkeypatch.setattr("spatial.routing._should_degrade_annotations", lambda: None)
    weights = {"distance": 0.9, "slope": 0.1, "scenery": 0.0}

    dry = compute_route(graph, 1, 4, weights=weights, detour_cap=2,
                        road_conditions=[], weather_info={"weather": "晴", "temperature": 20})
    wet_info = {"weather": "晴", "temperature": 20, "_route_slippery_override": True}
    wet = compute_route(graph, 1, 4, weights=weights, detour_cap=2,
                        road_conditions=[], weather_info=wet_info)

    assert dry["recommended_edges"] == [(1, 4, 0)]
    assert wet["recommended_edges"] == dry["recommended_edges"]
    assert wet["weather_applied"] is True
    assert wet["duration_min"] > dry["duration_min"]
