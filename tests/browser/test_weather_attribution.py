"""Static page + mocked weather API check for source attribution in Chromium."""

import json
import re
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = sync_playwright = None

pytestmark = pytest.mark.skipif(sync_playwright is None, reason="Playwright unavailable")
ROOT = Path(__file__).resolve().parents[2]


def _weather_payload(*, open_meteo=True):
    provider = {
        "provider": "Open-Meteo Weather Forecast API",
        "status": "ok" if open_meteo else "disabled",
        "data": ({
            "model_valid_time": "2026-12-24T12:15",
            "grid_center_wgs84": {"latitude": 30.544815, "longitude": 114.35294},
        } if open_meteo else None),
    }
    return {"data": {
        "weather": "阴", "temperature": 6, "label": "阴",
        "providers": {"amap": {"observation_time": "2026-12-24 20:00:00"},
                      "open_meteo": provider},
        "route_impact": {"slippery_slope_cost_applied": False},
        "attribution": ([{"name": "Open-Meteo", "license": "CC BY 4.0"}]
                        if open_meteo else []),
    }}


@pytest.mark.parametrize("open_meteo", [True, False])
def test_weather_badge_shows_model_time_and_only_active_attribution(open_meteo):
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT / "static"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()

            def route_request(route):
                if route.request.url.endswith("/api/weather"):
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps(_weather_payload(open_meteo=open_meteo), ensure_ascii=False),
                    )
                elif route.request.url.startswith(f"http://127.0.0.1:{server.server_port}/"):
                    route.continue_()
                else:
                    route.abort()

            page.route("**/*", route_request)
            page.goto(f"http://127.0.0.1:{server.server_port}/index.html", wait_until="domcontentloaded")
            badge = page.locator("#weather-badge")
            source = page.locator("#weather-source")
            expect(badge).to_be_visible()
            if open_meteo:
                expect(source).to_be_visible()
                expect(source).to_contain_text("CC BY 4.0")
                expect(badge).to_have_attribute("aria-label", re.compile("模型数据时刻：2026-12-24T12:15"))
                expect(badge).to_have_attribute("title", re.compile("格网中心 WGS84：30.544815, 114.35294"))
                assert "不作为现场路面观测" in badge.get_attribute("title")
                assert "项目规则转换" in badge.get_attribute("title")
            else:
                expect(source).to_be_hidden()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
