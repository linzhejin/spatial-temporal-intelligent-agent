"""Browser acceptance for version-scoped route previews and explicit adoption."""
from __future__ import annotations

import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = sync_playwright = None


pytestmark = pytest.mark.skipif(sync_playwright is None, reason="Playwright browser is unavailable")


@pytest.fixture(scope="module")
def static_site():
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    root = Path(__file__).resolve().parents[2] / "static"
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_unchanged_route_refreshes_verification_and_changed_route_waits_for_acceptance(
        static_site):
    version = {"value": "roads-old"}
    replan_bodies = []
    route_state = {
        "schema_version": 1,
        "route_id": "initial-route",
        "route_kind": "via",
        "original_query": "从信息学部经过桂园操场到星湖园食堂",
        "start": {"name": "信息学部", "type": "poi", "poi_id": "poi-start"},
        "end": {"name": "星湖园食堂", "type": "poi", "poi_id": "poi-end"},
        "via": {"type": "multi", "points": [{"name": "桂园操场", "type": "poi"}]},
        "itinerary": None,
        "tour": None,
        "legs": None,
        "travel_mode": "walk",
        "hard_constraints": {"avoid_steps": True},
        "strategy": {"name": "shortest", "source": "button", "weights": [1, 0, 0]},
        "data_version": "data-current",
        "road_condition_version": "roads-old",
    }

    def route_result(*, affected=False, state=None):
        state = state or route_state
        if affected:
            edge_ids = [[1, 4, 0], [4, 3, 0]]
            recommended = [{"lng": 114.351, "lat": 30.531}, {"lng": 114.359, "lat": 30.539}]
            distance = 1220
            events = [{"id": "closure-1", "road_name": "樱花大道", "action": "closure"}]
            new_state = {**state, "route_id": "preview-route", "road_condition_version": "roads-new"}
        else:
            edge_ids = [[1, 2, 0], [2, 3, 0]]
            recommended = [{"lng": 114.35, "lat": 30.53}, {"lng": 114.36, "lat": 30.54}]
            distance = 1400
            events = []
            new_state = {**state, "road_condition_version": version["value"]}
        return {
            "task_type": "path_planning",
            "response_kind": "route",
            "route_kind": "via",
            "route_state": new_state,
            "recommended": recommended,
            "shortest": recommended,
            "recommended_edge_ids": edge_ids,
            "recommended_length_m": distance,
            "shortest_length_m": distance,
            "distance_m": distance,
            "duration_min": 18,
            "mode": "walk",
            "start": new_state["start"],
            "end": new_state["end"],
            "route_events": events,
            "road_condition_overview": events,
            "pois": [],
            "steps": [],
            "explanation": "本地浏览器验收路线",
        }

    def respond(route, payload, status=200):
        route.fulfill(status=status, content_type="application/json; charset=utf-8",
                      body=json.dumps({"data": payload}, ensure_ascii=False))

    def handle(route):
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return
        if parsed.path == "/api/conversations" and request.method == "POST":
            respond(route, {"conversation_id": "route-preview-browser-test"})
        elif parsed.path.endswith("/messages") and request.method == "POST":
            respond(route, {"run_id": "route-preview-run-1"})
        elif parsed.path == "/api/runs/route-preview-run-1":
            respond(route, {
                "run_id": "route-preview-run-1",
                "task_id": "route-preview-task",
                "current_task_revision": 1,
                "status": "completed",
                "events": [],
                "result": route_result(),
            })
        elif parsed.path == "/api/road-conditions":
            respond(route, {
                "count": 0,
                "conditions": [],
                "active_event_version": version["value"],
                "data_version": "data-current",
            })
        elif parsed.path == "/api/route/replan" and request.method == "POST":
            body = request.post_data_json
            replan_bodies.append(body)
            if version["value"] == "roads-unrelated":
                respond(route, route_result(state={
                    **body["route_state"], "route_id": "unrelated-preview",
                    "road_condition_version": version["value"],
                }))
            else:
                respond(route, route_result(affected=True, state=body["route_state"]))
        elif parsed.path.startswith("/api/"):
            respond(route, {})
        else:
            route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
        context.add_init_script("""
            localStorage.setItem('whu_welcome_seen', 'true');
            const realSetInterval = window.setInterval.bind(window);
            const realSetTimeout = window.setTimeout.bind(window);
            window.setInterval = (fn, delay, ...args) =>
                realSetInterval(fn, delay === 30000 ? 100 : delay, ...args);
            window.setTimeout = (fn, delay, ...args) =>
                realSetTimeout(fn, delay === 30000 ? 100 : delay, ...args);
        """)
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle)
        page.goto(static_site, wait_until="domcontentloaded")

        expect(page.locator("#nl-input")).to_be_visible()
        page.locator("#nl-input").fill("从信息学部经过桂园操场到星湖园食堂")
        page.locator("#submit-btn").click()
        expect(page.locator("#recommended-distance")).to_have_text("1400 m", timeout=10000)
        expect(page.locator("#road-condition-update-notice")).to_be_hidden()

        with page.expect_response(lambda response: "/api/route/replan" in response.url, timeout=10000):
            version["value"] = "roads-unrelated"
        notice = page.locator("#road-condition-update-notice")
        expect(notice).to_contain_text("服务端已按新快照复核；更新核验状态后")
        expect(notice.get_by_role("button", name="更新路线核验状态")).to_be_visible()
        assert page.locator("#recommended-distance").inner_text().strip() == "1400 m"
        notice.get_by_role("button", name="更新路线核验状态").click()
        expect(notice).to_be_hidden()

        with page.expect_response(lambda response: "/api/route/replan" in response.url, timeout=10000):
            version["value"] = "roads-new"
        expect(notice).to_contain_text("樱花大道", timeout=10000)
        expect(notice.get_by_role("button", name="采用新路线")).to_be_visible()
        assert len(replan_bodies) == 2
        assert replan_bodies[-1]["route_state"]["via"] == route_state["via"]
        assert replan_bodies[-1]["route_state"]["hard_constraints"] == route_state["hard_constraints"]
        assert page.locator("#recommended-distance").inner_text().strip() == "1400 m"

        notice.get_by_role("button", name="采用新路线").click()
        expect(page.locator("#recommended-distance")).to_have_text("1220 m", timeout=10000)
        expect(notice).to_be_hidden()
        context.close()
        browser.close()
