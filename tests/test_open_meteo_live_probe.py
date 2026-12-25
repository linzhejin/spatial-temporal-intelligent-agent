"""Opt-in read-only live probe; normal CI never calls the public API."""

import os

import pytest

from spatial import weather


@pytest.mark.skipif(os.getenv("OPEN_METEO_LIVE_PROBE") != "1",
                    reason="set OPEN_METEO_LIVE_PROBE=1 for one read-only live request")
def test_open_meteo_current_live_probe(monkeypatch):
    monkeypatch.setenv("OPEN_METEO_WEATHER_ENABLED", "1")
    weather._open_meteo_cache.clear()
    result = weather.fetch_open_meteo_current(30.5365, 114.3630, force=True)
    assert result["status"] == "ok", result.get("error_code")
    assert result["data"]["data_type"] == "current_weather_model_estimate"
    assert result["data"]["grid_center_wgs84"]
    assert result["data"]["model_valid_time"]
