"""Static page + mocked API/GPS browser flow for conditional navigation.

The shipped HTML and JavaScript run in Chromium. The local HTTP handler gates
run/replan responses so loading and fallback states can be observed. It does
not verify Flask API security, real providers, physical GPS, or PostgreSQL.
"""

import base64
import json
import threading
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = sync_playwright = None


pytestmark = pytest.mark.skipif(sync_playwright is None, reason="Playwright unavailable")
TRANSPARENT_TILE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScL+kwAAAABJRU5ErkJggg=="
)


def _route_state(route_id, start_name="起点"):
    return {
        "schema_version": 1,
        "route_id": route_id,
        "route_kind": "direct",
        "original_query": "从起点到终点，前方道路保留备选",
        "start": {"name": start_name, "type": "poi"},
        "end": {"name": "终点", "type": "poi"},
        "travel_mode": "walk",
        "strategy": {"name": "shortest", "weights": {"distance": 1, "slope": 0, "scenery": 0}},
        "hard_constraints": {},
        "data_version": "graph-test-v1",
        "road_condition_version": "events-test-v1",
    }


def _option(route_id, points, start_name="起点"):
    return {
        "route_state": _route_state(route_id, start_name),
        "recommended": [{"lng": lng, "lat": 30.535} for lng in points],
        "steps": [
            {"type": "depart", "action": "depart", "cumulative_m": 0},
            {"type": "arrive", "action": "arrive", "cumulative_m": 400},
        ],
        "duration_min": 5,
        "distance_m": 400,
        "recommended_length_m": 400,
        "mode": "walk",
    }


def _conditional_route_result():
    departure = datetime.now(timezone.utc).timestamp()
    fallback = _option("fallback-route", [114.361, 114.362, 114.364, 114.366])
    open_route = _option("open-route", [114.361, 114.362, 114.363, 114.366])
    policy = {
        "status": "ready",
        "query": "前方道路是否通行",
        "fallback_label": "保底路线",
        "shared_prefix_edge_count": 1,
        "shared_prefix_distance_m": 180,
        "observation_cutoff_after_start_s": 300,
        "branches": [
            {"observation_outcome": "verified_open", "action": "select_route",
             "route_label": "开放备选"},
            {"observation_outcome": "verified_closed", "action": "select_route",
             "route_label": "保底路线"},
            {"observation_outcome": "unknown", "action": "follow_fallback",
             "route_label": "保底路线"},
        ],
        "route_options": {"开放备选": open_route, "保底路线": fallback},
        "evidence_basis": {
            "status": "unverified_hypothesis",
            "road_name": "East Road",
            "source_lineage_ids": ["source-a", "source-b"],
            "source_relationships": [{"status": "independent_verified"}],
            "time_window_assessment": {
                "status": "estimated_no_overlap",
                "eta_is_estimate": True,
                "field_truth_verified": False,
                "window_start": datetime.fromtimestamp(departure + 250, timezone.utc).isoformat(),
                "window_end": datetime.fromtimestamp(departure + 400, timezone.utc).isoformat(),
                "candidate_edge_windows": [{
                    "edge": [2, 3, 0], "distance_from_route_start_m": 180, "distance_m": 100,
                }],
            },
        },
        "verification_schedule": {
            "status": "scheduled",
            "query_kind": "manual_user_observation",
            "query_budget": 1,
            "response_deadline_epoch": 1_999_999_999,
        },
        "branch_policy_id": "browser-policy",
        "branch_token_base_route_id": "fallback-route",
        "branch_tokens": {
            "verified_open": "mock-server-signed-open-token",
            "verified_closed": "mock-server-signed-closed-token",
        },
    }
    return {
        "task_type": "path_planning",
        "response_kind": "route",
        "assistant_text": "路线已生成，前段保留保底方案。",
        "route_kind": "direct",
        "mode": "walk",
        "start": {"name": "起点"},
        "end": {"name": "终点"},
        "route_state": fallback["route_state"],
        "recommended": fallback["recommended"],
        "steps": fallback["steps"],
        "duration_min": fallback["duration_min"],
        "distance_m": fallback["distance_m"],
        "recommended_length_m": fallback["recommended_length_m"],
        "conditional_execution_policy": policy,
        "route_verification": {"status": "pass"},
    }


@pytest.fixture
def static_site():
    api = {
        "route_result": None,
        "replan_fails": False,
        "run_started": threading.Event(),
        "release_run": threading.Event(),
        "replan_started": threading.Event(),
        "release_replan": threading.Event(),
        "replan_payloads": [],
        "event_version": "events-test-v1",
        "data_version": "graph-test-v1",
        "monitor_replan_started": [threading.Event(), threading.Event()],
        "monitor_replan_release": [threading.Event(), threading.Event()],
        "monitor_replan_payloads": [],
        "receipts": [],
    }

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _json(self, body, status=200):
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            api["receipts"].append((self.command, urlsplit(self.path).path, status))

        def _data(self, body, status=200):
            self._json({"data": body}, status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/runs/conditional-browser-run":
                api["run_started"].set()
                if not api["release_run"].wait(timeout=10):
                    self._data({"error": "test gate timed out"}, 504)
                    return
                self._data({"run_id": "conditional-browser-run", "status": "completed",
                            "result": api["route_result"]})
            elif path == "/api/road-conditions":
                query = parse_qs(urlsplit(self.path).query)
                data = {"active_event_version": api["event_version"]}
                if query.get("include_route_data_version") == ["1"]:
                    data["data_version"] = api["data_version"]
                if query.get("include_live_traffic") == ["1"]:
                    data["live_traffic_status"] = "unavailable"
                self._data(data)
            elif path.startswith("/api/"):
                self._data({"status": "ok", "events": [], "version": "events-test-v1"})
            else:
                super().do_GET()

        def do_POST(self):
            path = urlsplit(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}
            if path == "/api/conversations":
                self._data({"conversation_id": "conditional-browser-session"})
            elif path.endswith("/messages"):
                self._data({"run_id": "conditional-browser-run"})
            elif path == "/api/route/replan":
                if "conditional_branch" in body:
                    api["replan_payloads"].append(body)
                    api["replan_started"].set()
                    if not api["release_replan"].wait(timeout=10):
                        self._json({"error": {"message": "test gate timed out"}}, 504)
                        return
                    if api["replan_fails"]:
                        self._json({"error": {"message": "本地测试模拟重算失败"}}, 503)
                    else:
                        replanned = _option(
                            "server-open-from-current", [114.3611, 114.3625, 114.366],
                            start_name="我的位置",
                        )
                        self._data(replanned)
                else:
                    api["monitor_replan_payloads"].append(body)
                    request_index = len(api["monitor_replan_payloads"]) - 1
                    api["monitor_replan_started"][request_index].set()
                    if not api["monitor_replan_release"][request_index].wait(timeout=10):
                        self._json({"error": {"message": "monitor test gate timed out"}}, 504)
                        return
                    replanned = _option(
                        "server-condition-preview-" + str(request_index + 1),
                        [114.3611, 114.3635, 114.366],
                        start_name="我的位置",
                    )
                    replanned["route_state"].update({
                        "road_condition_version": api["event_version"],
                        "data_version": api["data_version"],
                    })
                    replanned["recommended_edge_ids"] = [[1, 4, 0], [4, 3, 0]]
                    replanned["route_events"] = [{
                        "id": "event-v2", "road_name": "前方校园道路",
                        "action": "closure", "affected_modes": ["walk"],
                    }]
                    self._data(replanned)
            else:
                self._data({"status": "ok"})

    static_dir = Path(__file__).resolve().parents[2] / "static"
    handler = partial(QuietHandler, directory=str(static_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html", api
    finally:
        api["release_run"].set()
        api["release_replan"].set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("replan_fails", [False, True], ids=["server-route-loaded", "failure-keeps-fallback"])
def test_conditional_route_navigation_and_reentry(static_site, replan_fails):
    site_url, api = static_site
    api["route_result"] = _conditional_route_result()
    api["replan_fails"] = replan_fails
    loaded_assets = []
    page_errors = []
    console_errors = []
    failed_requests = []

    def block_external(route):
        parsed = urlsplit(route.request.url)
        host = (parsed.hostname or "").lower()
        if host in {"127.0.0.1", "localhost"}:
            route.continue_()
        elif (parsed.path.endswith("/appmaptile")
              and (host.endswith(".amap.com") or host.endswith(".autonavi.com")
                   or host.endswith(".amap.com.cn"))):
            route.fulfill(status=200, content_type="image/png", body=TRANSPARENT_TILE)
        else:
            route.abort()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 390, "height": 844},
            user_agent=("Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/129.0.0.0 Mobile Safari/537.36"),
            is_mobile=True,
            has_touch=True,
            permissions=["geolocation"],
            geolocation={"latitude": 30.535, "longitude": 114.361, "accuracy": 5},
            service_workers="block",
        )
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("console", lambda message: console_errors.append(message.text)
                if message.type == "error" else None)
        page.on("request", lambda request: loaded_assets.append(request.url)
                if ("/js/app.js?" in request.url or "/js/navigation.js?" in request.url
                    or "/js/road-condition-flow.js?" in request.url) else None)
        page.on("requestfailed", lambda request: failed_requests.append(request.url))
        page.route("https://**/*", block_external)
        page.goto(site_url, wait_until="networkidle")
        assert page.locator("body").evaluate("el => el.classList.contains('is-navigation-mode')")

        page.locator("#nl-input").fill("从起点到终点，前方道路保留备选并边走边查")
        page.locator("#submit-btn").click()
        assert api["run_started"].wait(timeout=3), api["receipts"]
        expect(page.locator("#chat-run-statuses")).to_be_visible(timeout=2000)
        expect(page.locator("#chat-run-statuses")).to_contain_text("正在为您规划路线")
        api["release_run"].set()
        expect(page.locator("#conditional-route-card")).to_be_visible(timeout=10000)
        expect(page.locator("#conditional-route-copy")).to_contain_text("人工查证")
        expect(page.locator("#conditional-route-copy")).to_contain_text("时间窗不重叠")
        expect(page.locator("#conditional-route-copy")).to_contain_text("不代表道路已确认开放")
        expect(page.locator("#conditional-route-copy")).to_contain_text("来源关系已由人工核实为独立")
        expect(page.locator("#conditional-route-copy")).to_contain_text("道路状态仍待核实")

        page.locator("#start-nav-btn").click()
        expect(page.locator("#nav-conditional-card")).to_be_visible(timeout=10000)
        expect(page.locator("#nav-conditional-copy")).to_contain_text("暂未与线索时间窗重叠")
        rechecked = page.evaluate("""() => {
          let now = Date.now();
          const originalNow = Date.now;
          Date.now = () => now;
          const fix = timestamp => window.WhuWalkerNavigation.onFix({
            gcjLat: 30.535, gcjLng: 114.361, lat: 30.535, lng: 114.361,
            accuracy: 5, timestamp,
          });
          fix(now);
          const before = window.WhuWalkerNavigation.getConditionalState().timeWindowAssessment;
          now += 31000;
          fix(now);
          const after = window.WhuWalkerNavigation.getConditionalState().timeWindowAssessment;
          Date.now = originalNow;
          return { before, after };
        }""")
        assert rechecked["before"]["status"] == "estimated_no_overlap", rechecked
        assert rechecked["after"]["status"] == "estimated_overlap", rechecked
        expect(page.locator("#nav-conditional-copy")).to_contain_text("与线索时间窗有重叠")
        expect(page.locator("#nav-conditional-copy")).to_contain_text("预计")
        branch = page.locator('#nav-conditional-card [data-conditional-outcome="verified_open"]')
        expect(branch).to_be_enabled()
        branch.click()
        assert api["replan_started"].wait(timeout=3)
        expect(page.locator("#nav-conditional-status")).to_contain_text("正在重新核验路线")
        expect(page.locator("#nav-conditional-status")).to_contain_text("继续沿保底路线")
        assert len(api["replan_payloads"]) == 1
        assert api["replan_payloads"][0]["conditional_branch"] == {
            "outcome": "verified_open",
            "base_route_id": "fallback-route",
            "token": "mock-server-signed-open-token",
        }
        assert api["replan_payloads"][0]["change"]["navigation_progress"]["start"]["name"] == "我的位置"
        api["release_replan"].set()

        expect(page.locator("#nav-conditional-status")).to_contain_text("已锁定", timeout=10000)
        if replan_fails:
            expect(page.locator("#nav-conditional-status")).to_contain_text("已锁定保底路线")
            expect(page.locator("#nav-conditional-copy")).to_contain_text("保底路线已锁定")
        else:
            expect(page.locator("#nav-conditional-copy")).to_contain_text("已按现场报告选择")

        # New adopted event versions trigger a server route preview from the
        # latest GPS. A response that arrives after hiding the page is ignored;
        # resume performs a fresh request and still requires user acceptance.
        route_ids_before_monitor = page.evaluate("""() => Object.keys(localStorage)
          .filter(key => key.startsWith('whu_walker:context:'))
          .map(key => { try { return JSON.parse(localStorage.getItem(key)).routeState.route_id; }
                        catch (_error) { return null; } })
          .filter(Boolean)""")
        api["event_version"] = "events-test-v2"
        page.evaluate("""() => {
          window.__roadVoiceCalls = [];
          const voice = window.WhuWalkerVoiceOutput;
          if (voice) voice.speak = (message, options) => window.__roadVoiceCalls.push({ message, options });
          window.__savedReplanProgress = window.WhuWalkerNavigation.getReplanProgress.bind(window.WhuWalkerNavigation);
          window.WhuWalkerNavigation.getReplanProgress = () => null;
          Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
          document.dispatchEvent(new Event('visibilitychange'));
          window.dispatchEvent(new Event('pagehide'));
          Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' });
          window.dispatchEvent(new Event('pageshow'));
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        notice = page.locator("#nav-road-condition-update-notice")
        expect(notice).to_be_visible(timeout=5000)
        expect(notice).to_contain_text("定位不新鲜")
        expect(notice).to_contain_text("请勿继续进入可能受影响的路段")
        assert page.evaluate("window.__roadVoiceCalls.length") == 1
        assert not api["monitor_replan_payloads"]
        retry = notice.locator('[data-action="retry-road-condition-preview"]')
        expect(retry).to_be_enabled()
        with page.expect_response(lambda response: "/api/road-conditions?version_only=1" in response.url):
            retry.click()
        assert not api["monitor_replan_payloads"]
        assert page.evaluate("window.__roadVoiceCalls.length") == 1
        page.evaluate("window.WhuWalkerNavigation.getReplanProgress = window.__savedReplanProgress")
        notice.locator('[data-action="retry-road-condition-preview"]').click()
        assert api["monitor_replan_started"][0].wait(timeout=5), api["receipts"]
        assert api["monitor_replan_payloads"][0]["change"]["navigation_progress"]["start"]["name"] == "我的位置"
        page.evaluate("""() => {
          Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
          document.dispatchEvent(new Event('visibilitychange'));
          window.dispatchEvent(new Event('pagehide'));
        }""")
        with page.expect_response(lambda response: response.url.endswith("/api/route/replan")) as late_response:
            api["monitor_replan_release"][0].set()
        assert late_response.value.status == 200

        page.evaluate("""() => {
          Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' });
          window.dispatchEvent(new Event('pageshow'));
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        assert api["monitor_replan_started"][1].wait(timeout=5), api["receipts"]
        assert api["monitor_replan_payloads"][1]["change"]["navigation_progress"]["start"]["name"] == "我的位置"
        with page.expect_response(lambda response: response.url.endswith("/api/route/replan")) as current_response:
            api["monitor_replan_release"][1].set()
        assert current_response.value.status == 200
        notice = page.locator("#nav-road-condition-update-notice")
        try:
            expect(notice).to_be_visible(timeout=5000)
        except AssertionError as error:
            raise AssertionError({
                "response": current_response.value.json(),
                "monitor_payloads": api["monitor_replan_payloads"],
                "notice_text": notice.text_content(),
                "notice_hidden": notice.get_attribute("hidden"),
                "console_errors": console_errors,
                "page_errors": page_errors,
            }) from error
        expect(notice).to_contain_text("请停下查看并确认新路线")
        assert "is-urgent" in (notice.get_attribute("class") or "")
        expect(notice.locator('[data-action="accept-road-condition-preview"]')).to_have_text("采用新路线")
        route_ids_after_monitor = page.evaluate("""() => Object.keys(localStorage)
          .filter(key => key.startsWith('whu_walker:context:'))
          .map(key => { try { return JSON.parse(localStorage.getItem(key)).routeState.route_id; }
                        catch (_error) { return null; } })
          .filter(Boolean)""")
        assert "server-condition-preview-1" not in route_ids_after_monitor, route_ids_after_monitor
        assert "server-condition-preview-2" not in route_ids_after_monitor, route_ids_after_monitor
        assert set(route_ids_before_monitor).issubset(set(route_ids_after_monitor)), route_ids_after_monitor
        geometry = page.evaluate("""() => {
          const notice = document.getElementById('nav-road-condition-update-notice');
          const conditional = document.getElementById('nav-conditional-card');
          return { noticeTop: notice.getBoundingClientRect().top,
            conditionalBottom: conditional.hidden ? 0 : conditional.getBoundingClientRect().bottom };
        }""")
        assert geometry["noticeTop"] >= geometry["conditionalBottom"], geometry
        page.set_viewport_size({"width": 360, "height": 480})
        page.evaluate("window.dispatchEvent(new Event('resize'))")
        compact_geometry = page.evaluate("""() => {
          const notice = document.getElementById('nav-road-condition-update-notice');
          const bottom = document.getElementById('nav-bottom');
          const card = document.getElementById('nav-card');
          const r = notice.getBoundingClientRect();
          return { top: r.top, bottom: r.bottom, cardBottom: card.getBoundingClientRect().bottom,
            controlsTop: bottom.getBoundingClientRect().top, height: innerHeight };
        }""")
        assert compact_geometry["top"] >= compact_geometry["cardBottom"], compact_geometry
        assert compact_geometry["bottom"] <= compact_geometry["controlsTop"], compact_geometry
        accept_preview = notice.locator('[data-action="accept-road-condition-preview"]')
        expect(accept_preview).to_be_enabled()
        accept_preview.scroll_into_view_if_needed()
        assert accept_preview.is_visible()
        if not replan_fails:
            accept_preview.click()
            expect(notice).to_be_hidden(timeout=5000)
            accepted_route_ids = page.evaluate("""() => Object.keys(localStorage)
              .filter(key => key.startsWith('whu_walker:context:'))
              .map(key => { try { return JSON.parse(localStorage.getItem(key)).routeState.route_id; }
                            catch (_error) { return null; } })
              .filter(Boolean)""")
            assert "server-condition-preview-2" in accepted_route_ids, accepted_route_ids

        page.locator("#nav-stop").click()
        expect(page.locator("#nav-overlay")).to_be_hidden()
        if replan_fails:
            expect(page.locator("#road-condition-update-notice")).to_be_visible()
        else:
            expect(page.locator("#road-condition-update-notice")).to_be_hidden()
        expect(page.locator("#conditional-route-card")).to_be_hidden()
        page.locator("#start-nav-btn").click()
        expect(page.locator("#nav-conditional-card")).to_be_hidden()
        if replan_fails:
            expect(page.locator("#nav-road-condition-update-notice")).to_be_visible()
        else:
            expect(page.locator("#nav-road-condition-update-notice")).to_be_hidden()
        saved_route_ids = page.evaluate("""() => Object.keys(localStorage)
          .filter(key => key.startsWith('whu_walker:context:'))
          .map(key => { try { return JSON.parse(localStorage.getItem(key)).routeState.route_id; }
                        catch (_error) { return null; } })
          .filter(Boolean)""")
        expected_route_id = "fallback-route" if replan_fails else "server-condition-preview-2"
        assert expected_route_id in saved_route_ids, saved_route_ids

        worker = page.request.get(site_url.replace("/index.html", "/sw.js")).text()
        assert "whu-walker-v168" in worker
        assert "/js/app.js?v=20261224-source-relation-copy-v1" in worker
        assert "/js/road-condition-flow.js?v=20261224-road-version-monitor-v1" in worker
        assert "/js/navigation.js?v=20261224-conditional-window-recheck-v1" in worker
        assert any("/js/app.js?v=20261224-source-relation-copy-v1" in url for url in loaded_assets)
        assert any("/js/road-condition-flow.js?v=20261224-road-version-monitor-v1" in url for url in loaded_assets)
        assert any("/js/navigation.js?v=20261224-conditional-window-recheck-v1" in url for url in loaded_assets)
        assert ("POST", "/api/conversations", 200) in api["receipts"]
        assert any(method == "POST" and path.endswith("/messages") and status == 200
                   for method, path, status in api["receipts"])
        assert any(method == "GET" and path == "/api/runs/conditional-browser-run" and status == 200
                   for method, path, status in api["receipts"])
        assert ("POST", "/api/route/replan", 503 if replan_fails else 200) in api["receipts"]
        assert any(method == "GET" and path == "/api/road-conditions" and status == 200
                   for method, path, status in api["receipts"])
        assert len(api["monitor_replan_payloads"]) == 2
        assert not page_errors, {"page_errors": page_errors, "failed_requests": failed_requests}
        local_failures = [url for url in failed_requests
                          if urlsplit(url).hostname in {"127.0.0.1", "localhost"}]
        unknown_external_failures = [
            url for url in failed_requests
            if (urlsplit(url).hostname or "").lower()
            not in {"127.0.0.1", "localhost"}
            and not ((urlsplit(url).hostname or "").lower().endswith(".amap.com")
                     or (urlsplit(url).hostname or "").lower().endswith(".autonavi.com")
                     or (urlsplit(url).hostname or "").lower().endswith(".amap.com.cn"))
        ]
        unexpected_console_errors = [message for message in console_errors
                                     if not (replan_fails and "503 (Service Unavailable)" in message)]
        assert not local_failures, {"local_failures": local_failures}
        assert not unknown_external_failures, {
            "unknown_external_failures": unknown_external_failures,
        }
        assert not unexpected_console_errors, {
            "console_errors": console_errors,
            "failed_requests": failed_requests,
        }
        context.close()
        browser.close()
