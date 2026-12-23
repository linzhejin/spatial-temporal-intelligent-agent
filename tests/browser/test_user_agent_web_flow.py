"""PC/mobile browser flow for clarification, mode changes, and POI selection.

Run with ``python -m pytest -q tests/browser/test_user_agent_web_flow.py``.
The page is served locally and only the task API is mocked; no model, database,
production service, location permission, or external tile server is used.
"""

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


pytestmark = pytest.mark.skipif(
    sync_playwright is None,
    reason="install development Playwright and Chromium to run browser acceptance",
)


@pytest.fixture(scope="module")
def static_site():
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    static_dir = Path(__file__).resolve().parents[2] / "static"
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(static_dir)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("viewport", "user_agent", "is_mobile", "expected_mode"),
    [
        ({"width": 1440, "height": 1000}, None, False, "is-planning-mode"),
        (
            {"width": 390, "height": 844},
            "Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/129.0.0.0 Mobile Safari/537.36",
            True,
            "is-navigation-mode",
        ),
    ],
    ids=["pc", "mobile-web"],
)
def test_user_keeps_clarification_and_candidate_task_when_switching_mode(
    static_site, viewport, user_agent, is_mobile, expected_mode,
):
    messages = []
    runs = {}
    run_number = 0
    clarify_result = {
        "task_type": "path_planning",
        "response_kind": "clarify",
        "clarify": {
            "question": "\u60f3\u6253\u4ec0\u4e48\u7403\uff1f",
            "options": [
                "\u7bee\u7403", "\u7fbd\u6bdb\u7403", "\u4e52\u4e53\u7403",
                "\u8db3\u7403", "\u5176\u4ed6\u7403\u7c7b",
            ],
        },
    }
    candidate_result = {
        "task_type": "path_planning",
        "response_kind": "candidates",
        "message": "\u627e\u5230\u9644\u8fd1\u7684\u7bee\u7403\u573a\uff0c\u70b9\u4e00\u4e2a\u7ee7\u7eed\u89c4\u5212\u3002",
        "candidates": [
            {
                "poi_id": "whu-gongxue-basketball-court",
                "name": "\u5de5\u5b66\u90e8\u7bee\u7403\u573a",
                "activity_labels": ["\u7bee\u7403"],
                "campus": "\u5de5\u5b66\u90e8",
                "distance_m": 255,
                "lng": 114.362,
                "lat": 30.536,
            },
        ],
    }
    route_result = {
        "task_type": "path_planning",
        "route_kind": "direct",
        "recommended": [
            {"lng": 114.361, "lat": 30.535},
            {"lng": 114.362, "lat": 30.536},
        ],
        "shortest": [
            {"lng": 114.361, "lat": 30.535},
            {"lng": 114.362, "lat": 30.536},
        ],
        "recommended_length_m": 255.0,
        "shortest_length_m": 255.0,
        "duration_min": 3.0,
        "shortest_duration_min": 3.0,
        "overlap_rate": 1.0,
        "mode": "bike",
        "start": {"name": "\u4fe1\u606f\u5b66\u90e8"},
        "end": {
            "poi_id": "whu-gongxue-basketball-court",
            "name": "\u5de5\u5b66\u90e8\u7bee\u7403\u573a",
        },
        "strategy": {"name": "shortest", "weights": {"distance": 1, "slope": 0, "scenery": 0}},
        "greenery_level_avg_recommended": 4.2,
        "greenery_ndvi_avg_recommended": 0.41,
        "greenery_coverage_recommended": 1.0,
        "route_verification": {"status": "pass", "field_truth_verified": False},
        "road_conditions_applied": 2,
        "route_events": [{"id": "local-notice", "action": "slowdown",
                          "road_name": "科技路", "name": "人流较多"}],
        "explanation": "\u8def\u7ebf\u5df2\u89c4\u5212\uff0c\u672b\u7aef\u63a5\u9a73\u4ecd\u9700\u73b0\u573a\u786e\u8ba4\u3002",
    }
    custom_ball_candidate_result = {
        "task_type": "path_planning",
        "response_kind": "candidates",
        "message": "\u8fd9\u662f\u6d4f\u89c8\u5668\u9a8c\u6536\u7528\u7684\u5408\u6210\u5019\u9009\u70b9\u3002",
        "candidates": [{
            "poi_id": "local-test-rugby-place",
            "name": "\u6d4b\u8bd5\u6a44\u6984\u7403\u5019\u9009\u70b9",
            "activity_labels": ["\u6a44\u6984\u7403"],
            "campus": "\u6d4b\u8bd5\u6821\u533a",
            "distance_m": 310,
            "lng": 114.363,
            "lat": 30.537,
        }],
    }
    route_comparison_result = {
        "task_type": "chat",
        "response_kind": "route_comparison",
        "reply": "已比较四种策略，时间为估算值；比较不会改变当前地图路线。",
        "route_comparison": {
            "status": "partial",
            "start_name": "信息学部",
            "end_name": "卓尔体育馆",
            "mode": "bike",
            "alternatives": [
                {"strategy": "shortest", "label": "最短路径", "distance_m": 500,
                 "duration_min": 7.0, "distance_delta_from_shortest_m": 0,
                 "slope_level_avg": 2.5, "scenery_level_avg": 3.0},
                {"strategy": "flat", "label": "平坦优先", "distance_m": 540,
                 "duration_min": 7.8, "distance_delta_from_shortest_m": 40,
                 "slope_level_avg": 1.7, "scenery_level_avg": 2.4},
                {"strategy": "greenery", "label": "绿意优先", "distance_m": 560,
                 "duration_min": 7.9, "distance_delta_from_shortest_m": 60,
                 "greenery_level_avg": 4.4, "greenery_ndvi_avg": 0.42,
                 "greenery_coverage": 0.92},
            ],
            "unavailable": [
                {"strategy": "scenery", "label": "风景优先", "reason": "当前无可行路线"},
            ],
        },
    }
    no_route_result = {
        "task_type": "chat", "response_kind": "no_route",
        "reply": "当前路网下没有可通行的完整路线。",
        "route_state": {
            "start": {"name": "梅园综合楼"},
            "end": {"name": "武汉大学图书馆"},
            "travel_mode": "walk", "hard_constraints": {},
        },
    }
    results = [clarify_result, candidate_result, route_result, clarify_result,
               custom_ball_candidate_result, route_comparison_result,
               no_route_result]

    def json_response(route, payload, status=200):
        route.fulfill(
            status=status,
            content_type="application/json; charset=utf-8",
            body=json.dumps(payload, ensure_ascii=False),
        )

    def handle_request(route):
        nonlocal run_number
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return

        if parsed.path == "/api/conversations" and request.method == "POST":
            json_response(route, {"data": {"conversation_id": "local-web-flow-conversation"}})
            return
        if parsed.path.endswith("/messages") and request.method == "POST":
            body = request.post_data_json
            messages.append(body)
            run_number += 1
            run_id = f"local-run-{run_number}"
            runs[run_id] = results[run_number - 1]
            json_response(route, {"data": {"run_id": run_id}})
            return
        if parsed.path.startswith("/api/runs/") and request.method == "GET":
            run_id = parsed.path.rsplit("/", 1)[-1]
            index = int(run_id.rsplit("-", 1)[-1])
            json_response(route, {"data": {
                "run_id": run_id,
                "task_id": "local-basketball-task" if index <= 3 else "local-other-ball-task",
                "current_task_revision": index if index <= 3 else index - 3,
                "status": "completed",
                "events": [],
                "result": runs[run_id],
            }})
            return
        if parsed.path == "/api/weather":
            json_response(route, {"data": {"weather": "\u6674", "temperature": 20}})
            return
        if parsed.path == "/api/road-conditions":
            json_response(route, {"data": {
                "count": 0,
                "conditions": [],
                "active_event_version": "local-static-test",
            }})
            return
        if parsed.path.startswith("/api/"):
            json_response(route, {"data": {}})
            return
        route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context_args = {
            "viewport": viewport,
            "is_mobile": is_mobile,
            "has_touch": is_mobile,
            "permissions": [],
            "service_workers": "block",
        }
        if user_agent:
            context_args["user_agent"] = user_agent
        context = browser.new_context(**context_args)
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.goto(static_site, wait_until="domcontentloaded")

        body_classes = (page.locator("body").get_attribute("class") or "").split()
        assert expected_mode in body_classes
        if is_mobile:
            resizer = page.locator("#mobile-panel-resizer")
            initial_ratio = int(resizer.get_attribute("aria-valuenow"))
            bounds = resizer.bounding_box()
            assert bounds is not None
            drag_x = bounds["x"] + bounds["width"] / 2
            drag_y = bounds["y"] + bounds["height"] / 2
            page.mouse.move(drag_x, drag_y)
            page.mouse.down()
            page.mouse.move(drag_x, drag_y + 64, steps=4)
            page.mouse.up()
            assert int(resizer.get_attribute("aria-valuenow")) > initial_ratio
            expect(page.locator("body")).not_to_have_class("is-resizing-mobile-panels")

            # Chromium CDP touch input exercises the pointer-event path used by
            # a touchscreen. This remains browser emulation, not Android-device QA.
            touch_ratio = int(resizer.get_attribute("aria-valuenow"))
            touch_bounds = resizer.bounding_box()
            assert touch_bounds is not None
            touch_x = round(touch_bounds["x"] + touch_bounds["width"] / 2)
            touch_y = round(touch_bounds["y"] + touch_bounds["height"] / 2)
            cdp = context.new_cdp_session(page)
            cdp.send("Input.dispatchTouchEvent", {
                "type": "touchStart",
                "touchPoints": [{"x": touch_x, "y": touch_y, "id": 1, "force": 1}],
            })
            cdp.send("Input.dispatchTouchEvent", {
                "type": "touchMove",
                "touchPoints": [{
                    "x": touch_x, "y": touch_y + 48, "id": 1, "force": 1,
                }],
            })
            cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
            assert int(resizer.get_attribute("aria-valuenow")) > touch_ratio
            expect(page.locator("body")).not_to_have_class("is-resizing-mobile-panels")
            cdp.detach()
        input_box = page.locator("#nl-input")
        input_box.fill("\u53bb\u6253\u7403")
        page.locator("#submit-btn").click()
        basketball = page.locator(".clarify-chip").nth(0)
        expect(basketball).to_be_visible(timeout=10000)
        expect(page.locator(".clarify-chip")).to_have_count(5)
        assert len(messages) == 1
        assert messages[0]["query"] == "\u53bb\u6253\u7403"

        page.locator('.travel-mode-btn[data-travel-mode="bike"]').click()
        expect(page.locator('.travel-mode-btn[data-travel-mode="bike"]')).to_have_attribute(
            "aria-pressed", "true",
        )
        assert len(messages) == 1, "changing mode must not submit a new conversation turn"

        basketball.click()
        candidate = page.locator(".candidate-card").nth(0)
        expect(candidate).to_be_visible(timeout=10000)
        expect(candidate).to_contain_text("255")
        assert len(messages) == 2
        assert messages[1]["query"] == "\u7bee\u7403"
        assert messages[1]["travel_mode"] == "bike"
        assert messages[1]["continuation_task_id"] == "local-basketball-task"
        assert messages[1]["base_revision"] == 1
        expect(page.locator(".clarify-chips")).to_have_count(0)
        expect(page.locator("#chat-content")).to_contain_text("想打什么球？")
        expect(page.locator("#chat-content .chat-bubble-user").last).to_contain_text("篮球")

        candidate.click()
        expect(page.locator("#results-section")).to_be_visible(timeout=10000)
        assert len(messages) == 3
        assert messages[2]["query"] == "\u53bb\u5de5\u5b66\u90e8\u7bee\u7403\u573a"
        assert messages[2]["travel_mode"] == "bike"
        assert messages[2]["continuation_task_id"] == "local-basketball-task"
        assert messages[2]["base_revision"] == 2
        assert messages[2]["selected_poi_id"] == "whu-gongxue-basketball-court"
        assert page.locator("#estimated-duration").inner_text().strip()
        expect(page.locator("#route-environment-summary")).to_contain_text("路侧绿量（遥感非实时）4.2/5")
        expect(page.locator("#route-environment-summary")).to_contain_text("NDVI 路段覆盖 100%")
        expect(page.locator("#chat-content")).not_to_contain_text(
            "\u672a\u5b9e\u5730\u786e\u8ba4\u9053\u8def\u5f53\u524d\u53ef\u901a\u884c",
        )
        expect(page.locator("#chat-content")).to_contain_text("科技路")
        expect(page.locator("#chat-content")).to_contain_text("人流较多")
        route_distance_before_comparison = page.locator("#recommended-distance").inner_text().strip()
        route_duration_before_comparison = page.locator("#estimated-duration").inner_text().strip()

        input_box.fill("\u53bb\u6253\u7403")
        with page.expect_response(lambda response: "/api/runs/local-run-4?" in response.url):
            page.locator("#submit-btn").click()
        expect(page.locator(".clarify-chips")).to_have_count(1, timeout=10000)
        latest_clarification = page.locator(".clarify-chips").last
        expect(latest_clarification.locator(".clarify-chip")).to_have_count(5, timeout=10000)
        assert len(messages) == 4
        assert messages[3]["query"] == "\u53bb\u6253\u7403"
        assert "continuation_task_id" not in messages[3]

        latest_clarification.locator(".clarify-chip").nth(4).click()
        expect(input_box).to_be_focused()
        expect(page.locator(".clarify-chips")).to_have_count(0)
        assert "\u8865\u5145\u7403\u7c7b" in input_box.get_attribute("placeholder")
        assert len(messages) == 4, "the catch-all option should ask for free text, not submit a task"
        input_box.fill("\u6a44\u6984\u7403")
        with page.expect_response(lambda response: "/api/runs/local-run-5?" in response.url):
            page.locator("#submit-btn").click()
        expect(page.locator(".candidate-cards")).to_have_count(2, timeout=10000)
        candidate = page.locator(".candidate-cards").last.locator(".candidate-card").nth(0)
        expect(candidate).to_be_visible(timeout=10000)
        expect(candidate).to_contain_text("\u6d4b\u8bd5\u6a44\u6984\u7403\u5019\u9009\u70b9")
        assert len(messages) == 5
        assert messages[4]["query"] == "\u6a44\u6984\u7403"
        assert "continuation_task_id" not in messages[4]
        assert "base_revision" not in messages[4]

        input_box.fill("比较路线策略")
        with page.expect_response(lambda response: "/api/runs/local-run-6?" in response.url):
            page.locator("#submit-btn").click()
        comparison = page.locator(".route-comparison-card")
        expect(comparison).to_be_visible(timeout=10000)
        expect(comparison).to_contain_text("信息学部 → 卓尔体育馆")
        expect(comparison).to_contain_text("最短路径")
        expect(comparison).to_contain_text("500 m")
        expect(comparison).to_contain_text("比最短多 40 m")
        expect(comparison).to_contain_text("风景优先")
        expect(comparison).to_contain_text("绿意优先")
        expect(comparison).to_contain_text("NDVI 0.42")
        expect(comparison).to_contain_text("绿量覆盖 92%")
        expect(comparison).to_contain_text("当前无可行路线")
        # Route comparison is read-only: retain the existing route and its metrics.
        expect(page.locator("#results-section")).to_be_visible()
        assert page.locator("#recommended-distance").inner_text().strip() == route_distance_before_comparison
        assert page.locator("#estimated-duration").inner_text().strip() == route_duration_before_comparison
        assert len(messages) == 6

        input_box.fill("从梅园综合楼到武汉大学图书馆，现在能走吗")
        with page.expect_response(lambda response: "/api/runs/local-run-7?" in response.url):
            page.locator("#submit-btn").click()
        expect(page.locator("#chat-content")).to_contain_text("当前路网下没有可通行的完整路线。")
        expect(page.locator("#results-section")).to_be_hidden()
        assert len(messages) == 7

        context.close()
        browser.close()


def test_greenery_strategy_button_stages_an_explicit_route_preference(static_site):
    def handle_request(route):
        parsed = urlsplit(route.request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return
        if parsed.path == "/api/conversations":
            route.fulfill(
                status=200, content_type="application/json; charset=utf-8",
                body=json.dumps({"data": {"conversation_id": "greenery-button-test"}}),
            )
            return
        if parsed.path.startswith("/api/"):
            route.fulfill(
                status=200, content_type="application/json; charset=utf-8",
                body=json.dumps({"data": {}}, ensure_ascii=False),
            )
            return
        route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.add_init_script("localStorage.setItem('whu_welcome_seen', 'true')")
        page.goto(static_site, wait_until="domcontentloaded")
        greenery = page.locator('.route-strategy-btn[data-route-strategy="greenery"]')
        expect(greenery).to_be_visible()
        expect(greenery).to_have_text("绿意优先")
        greenery.click()
        expect(page.locator("#nl-input")).to_have_value("全程绿意优先，")
        expect(greenery).to_have_attribute("aria-pressed", "true")
        browser.close()


def test_user_can_retry_submission_and_start_a_fresh_session(static_site):
    """Exercise automatic retry after a transient error, cancel, and clean-session behavior."""
    submissions = []
    created_conversations = []
    cancelled_runs = set()
    fail_once = {"value": True}

    def json_response(route, payload, status=200):
        route.fulfill(
            status=status,
            content_type="application/json; charset=utf-8",
            body=json.dumps(payload, ensure_ascii=False),
        )

    def handle_request(route):
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return

        if parsed.path == "/api/conversations" and request.method == "POST":
            conversation_id = f"local-conversation-{len(created_conversations) + 1}"
            created_conversations.append(conversation_id)
            json_response(route, {"data": {"conversation_id": conversation_id}})
            return
        if parsed.path.endswith("/messages") and request.method == "POST":
            body = request.post_data_json
            submissions.append((parsed.path.split("/")[3], body["query"], body["request_id"]))
            if fail_once["value"]:
                fail_once["value"] = False
                json_response(route, {
                    "error": "internal_error",
                    "message": "temporary test failure",
                }, status=503)
                return
            if body["query"] == "\u5904\u7406\u4e2d":
                run_id = "local-active-run"
            elif body["query"] == "\u65b0\u4f1a\u8bdd":
                run_id = "local-fresh-run"
            else:
                run_id = "local-retry-run"
            json_response(route, {"data": {"run_id": run_id}})
            return
        if parsed.path.endswith("/cancel") and request.method == "POST":
            cancelled_runs.add(parsed.path.split("/")[-2])
            json_response(route, {"data": {"status": "cancelled"}})
            return
        if parsed.path == "/api/runs/local-active-run":
            status = "cancelled" if "local-active-run" in cancelled_runs else "running"
            json_response(route, {"data": {
                "run_id": "local-active-run",
                "task_id": "old-task",
                "current_task_revision": 1,
                "status": status,
                "events": [],
                "error": {"message": "cancelled"} if status == "cancelled" else None,
            }})
            return
        if parsed.path == "/api/runs/local-fresh-run":
            json_response(route, {"data": {
                "run_id": "local-fresh-run",
                "task_id": "fresh-task",
                "current_task_revision": 1,
                "status": "completed",
                "events": [],
                "result": {"task_type": "chat", "reply": "\u65b0\u4f1a\u8bdd\u5df2\u6b63\u5e38\u54cd\u5e94"},
            }})
            return
        if parsed.path == "/api/runs/local-retry-run":
            json_response(route, {"data": {
                "run_id": "local-retry-run",
                "task_id": "retry-task",
                "current_task_revision": 1,
                "status": "completed",
                "events": [],
                "result": {"task_type": "chat", "reply": "\u91cd\u8bd5\u5df2\u6210\u529f"},
            }})
            return
        if parsed.path == "/api/weather":
            json_response(route, {"data": {"weather": "\u6674", "temperature": 20}})
            return
        if parsed.path == "/api/road-conditions":
            json_response(route, {"data": {"count": 0, "conditions": []}})
            return
        if parsed.path.startswith("/api/"):
            json_response(route, {"data": {}})
            return
        route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.goto(static_site, wait_until="domcontentloaded")
        input_box = page.locator("#nl-input")
        submit = page.locator("#submit-btn")

        input_box.fill("\u7b2c\u4e00\u6b21\u63d0\u4ea4")
        with page.expect_response(lambda response: response.url.endswith("/messages") and response.request.method == "POST"):
            submit.click()
        expect(page.locator("#chat-content")).to_contain_text(
            "\u91cd\u8bd5\u5df2\u6210\u529f",
            timeout=15000,
        )
        assert input_box.input_value() == ""
        assert len(submissions) == 2
        assert submissions[0][:2] == submissions[1][:2]
        assert submissions[0][2] == submissions[1][2]
        assert submissions[0][0] == "local-conversation-1"

        input_box.fill("\u5904\u7406\u4e2d")
        with page.expect_response(lambda response: "/api/runs/local-active-run?" in response.url):
            submit.click()
        with page.expect_response(lambda response: response.url.endswith("/api/runs/local-active-run/cancel")) as cancelled:
            page.locator("#reset-btn").click()
        assert cancelled.value.status == 200
        assert "local-active-run" in cancelled_runs
        expect(page.locator("#chat-content .chat-bubble-row")).to_have_count(0)

        input_box.fill("\u65b0\u4f1a\u8bdd")
        with page.expect_response(lambda response: response.url.endswith("/messages") and response.request.method == "POST"):
            submit.click()
        expect(page.locator("#chat-content")).to_contain_text(
            "\u65b0\u4f1a\u8bdd\u5df2\u6b63\u5e38\u54cd\u5e94",
            timeout=10000,
        )
        assert len(submissions) == 4
        assert submissions[2][:2] == ("local-conversation-1", "\u5904\u7406\u4e2d")
        assert submissions[-1][:2] == ("local-conversation-2", "\u65b0\u4f1a\u8bdd")
        assert "\u7b2c\u4e00\u6b21\u63d0\u4ea4" not in page.locator("#chat-content").inner_text()

        context.close()
        browser.close()


def test_mobile_refresh_restores_the_same_conversation_and_active_run(static_site):
    created_conversations = []
    restored_conversations = []
    submitted_messages = []
    active_run_polls = 0
    allow_completion = {"value": False}

    def json_response(route, payload):
        route.fulfill(status=200, content_type="application/json; charset=utf-8",
                      body=json.dumps(payload, ensure_ascii=False))

    def handle_request(route):
        nonlocal active_run_polls
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return

        if parsed.path == "/api/conversations" and request.method == "POST":
            conversation_id = "refresh-resume-conversation"
            created_conversations.append(conversation_id)
            json_response(route, {"data": {"conversation_id": conversation_id}})
            return
        if parsed.path == "/api/conversations/refresh-resume-conversation" and request.method == "GET":
            restored_conversations.append(parsed.path)
            json_response(route, {"data": {
                "messages": [{"seq": 1, "role": "user", "content": "第一句", "task_id": "task-1"}],
                "tasks": [],
                "active_runs": [{"run_id": "active-run", "task_id": "task-1",
                                 "message_seq": 1, "query": "第一句", "status": "running"}],
            }})
            return
        if parsed.path.endswith("/messages") and request.method == "POST":
            conversation_id = parsed.path.split("/")[3]
            body = request.post_data_json
            submitted_messages.append((conversation_id, body["query"]))
            run_id = "active-run" if body["query"] == "第一句" else "second-run"
            json_response(route, {"data": {"run_id": run_id}})
            return
        if parsed.path == "/api/runs/active-run":
            active_run_polls += 1
            if active_run_polls >= 3 and allow_completion["value"]:
                json_response(route, {"data": {"run_id": "active-run", "task_id": "task-1",
                    "status": "completed", "events": [],
                    "result": {"task_type": "chat", "response_kind": "chat", "reply": "首轮已完成"}}})
            else:
                json_response(route, {"data": {"run_id": "active-run", "task_id": "task-1",
                    "status": "running", "events": []}})
            return
        if parsed.path == "/api/runs/second-run":
            json_response(route, {"data": {"run_id": "second-run", "status": "completed", "events": [],
                "result": {"task_type": "chat", "response_kind": "chat", "reply": "第二轮已完成"}}})
            return
        if parsed.path.startswith("/api/"):
            json_response(route, {"data": {}})
            return
        route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True,
                                     has_touch=True, service_workers="block")
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.goto(static_site, wait_until="domcontentloaded")
        page.locator("#nl-input").fill("第一句")
        with page.expect_response(lambda response: response.url.endswith("/messages")
                                  and response.request.method == "POST"):
            page.locator("#submit-btn").click()
        with page.expect_response(lambda response: "/api/runs/active-run?" in response.url):
            pass
        status = page.locator("#chat-run-statuses .chat-run-status-row")
        expect(status).to_be_visible(timeout=10000)
        expect(status.locator("button")).to_have_text("取消")

        with page.expect_response(lambda response: response.url.endswith(
                "/api/conversations/refresh-resume-conversation")):
            page.reload(wait_until="domcontentloaded")
        with page.expect_response(lambda response: "/api/runs/active-run?" in response.url):
            pass
        status = page.locator("#chat-run-statuses .chat-run-status-row")
        expect(status).to_be_visible(timeout=10000)
        expect(status.locator("button")).to_have_text("取消")
        assert page.locator("#chat-run-statuses").evaluate(
            "element => !document.querySelector('#chat-content').contains(element)")
        expect(page.locator("#chat-content")).not_to_contain_text("正在处理")

        allow_completion["value"] = True
        expect(page.locator("#chat-content")).to_contain_text("首轮已完成", timeout=15000)
        expect(page.locator("#chat-run-statuses")).to_be_hidden(timeout=10000)

        page.locator("#nl-input").fill("第二句")
        with page.expect_response(lambda response: response.url.endswith("/messages")
                                  and response.request.method == "POST"):
            page.locator("#submit-btn").click()
        expect(page.locator("#chat-content")).to_contain_text("第二轮已完成", timeout=10000)

        assert created_conversations == ["refresh-resume-conversation"]
        assert restored_conversations == ["/api/conversations/refresh-resume-conversation"]
        assert submitted_messages == [("refresh-resume-conversation", "第一句"),
                                      ("refresh-resume-conversation", "第二句")]
        assert active_run_polls >= 3
        context.close()
        browser.close()


@pytest.mark.parametrize("mobile", [False, True], ids=["pc", "mobile-web"])
def test_nearest_place_route_does_not_repeat_the_shortlist_in_chat(static_site, mobile):
    """Route delivery stays concise when the result also contains ranked places."""
    result = {
        "task_type": "path_planning", "response_kind": "route",
        "route_kind": "direct", "mode": "walk",
        "start": {"name": "信息学部"}, "end": {"name": "食堂甲"},
        "recommended": [
            {"lng": 114.361, "lat": 30.535},
            {"lng": 114.362, "lat": 30.536},
        ],
        "shortest": [
            {"lng": 114.361, "lat": 30.535},
            {"lng": 114.362, "lat": 30.536},
        ],
        "recommended_length_m": 210, "shortest_length_m": 210,
        "duration_min": 3, "shortest_duration_min": 3,
        "strategy": {"name": "shortest"},
        "road_conditions_applied": 2,
        "route_events": [
            {"action": "slowdown", "road_name": "科技路", "name": "行人较多", "direction": "forward"},
        ],
        "recommendation_candidates": [
            {"poi_id": "a", "name": "食堂甲", "distance_m": 210},
            {"poi_id": "b", "name": "食堂乙", "distance_m": 340},
            {"poi_id": "c", "name": "食堂丙", "distance_m": 510},
        ],
        "explanation": "步行路线已生成。 天气参考：晴、22°C。",
        "weather": {"weather": "晴", "temperature": 22},
    }

    def handle_request(route):
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return
        data = None
        if parsed.path == "/api/conversations" and request.method == "POST":
            data = {"conversation_id": "nearest-test"}
        elif parsed.path.endswith("/messages") and request.method == "POST":
            data = {"run_id": "nearest-run"}
        elif parsed.path == "/api/runs/nearest-run":
            data = {"run_id": "nearest-run", "status": "completed", "events": [],
                    "task_id": "nearest-task", "current_task_revision": 1,
                    "result": result}
        elif parsed.path == "/api/weather":
            data = {"weather": "晴", "temperature": 20}
        elif parsed.path == "/api/road-conditions":
            data = {"count": 0, "conditions": []}
        elif parsed.path.startswith("/api/"):
            data = {}
        if data is not None:
            route.fulfill(status=200, content_type="application/json; charset=utf-8",
                          body=json.dumps({"data": data}, ensure_ascii=False))
        else:
            route.continue_()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 390 if mobile else 1440, "height": 844 if mobile else 1000},
            is_mobile=mobile, has_touch=mobile, service_workers="block",
        )
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.goto(static_site, wait_until="domcontentloaded")
        page.locator("#nl-input").fill("推荐附近3个食堂并规划到最近的一个，顺便查天气")
        page.locator("#submit-btn").click()

        chat = page.locator("#chat-content")
        expect(chat).not_to_contain_text("食堂乙", timeout=10000)
        expect(chat).not_to_contain_text("食堂丙")
        expect(chat).to_contain_text("晴")
        expect(chat).to_contain_text("22")
        expect(page.locator("#results-section")).to_be_visible()
        assistant_reply = page.locator("#chat-content .chat-bubble-reply .chat-bubble-text").last
        expect(assistant_reply).not_to_contain_text("科技路")
        road_notice = page.locator("#road-conditions-notice")
        expect(road_notice).to_be_visible()
        expect(road_notice).to_contain_text("科技路")
        expect(road_notice).to_contain_text("行人较多")
        expect(road_notice).not_to_contain_text("已核对")
        assert page.locator("body").inner_text().count("科技路") == 1

        result["assistant_text"] = "科技路正在缓行，人流较多。"
        page.locator("#nl-input").fill("把沿途提醒说得简单些")
        page.locator("#submit-btn").click()
        assistant_reply = page.locator("#chat-content .chat-bubble-reply .chat-bubble-text").last
        expect(assistant_reply).to_contain_text("科技路正在缓行")
        expect(road_notice).to_be_hidden()
        assert page.locator("body").inner_text().count("科技路") == 1
        context.close()
        browser.close()


def test_mobile_wait_status_is_outside_chat_and_supports_retry_and_cancel(static_site):
    cancelled_runs = []
    poll_attempts = 0

    def handle_request(route):
        nonlocal poll_attempts
        request = route.request
        parsed = urlsplit(request.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
            return
        if parsed.path == "/api/conversations" and request.method == "POST":
            data = {"conversation_id": "wait-status-test"}
        elif parsed.path.endswith("/messages") and request.method == "POST":
            data = {"run_id": "wait-status-run"}
        elif parsed.path == "/api/runs/wait-status-run" and request.method == "GET":
            poll_attempts += 1
            if poll_attempts == 1:
                route.abort()
                return
            data = {
                "run_id": "wait-status-run",
                "status": "cancelled" if cancelled_runs else "running",
                "events": [],
            }
        elif parsed.path == "/api/runs/wait-status-run/cancel" and request.method == "POST":
            cancelled_runs.append(request.post_data_json)
            data = {"cancelled": True}
        elif parsed.path.startswith("/api/"):
            data = {}
        else:
            route.continue_()
            return
        route.fulfill(status=200, content_type="application/json; charset=utf-8",
                      body=json.dumps({"data": data}, ensure_ascii=False))

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True,
            service_workers="block",
        )
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        page = context.new_page()
        page.on("pageerror", lambda error: pytest.fail(f"browser page error: {error}"))
        page.route("**/*", handle_request)
        page.goto(static_site, wait_until="domcontentloaded")
        page.locator("#nl-input").fill("查一下今天武汉的天气")
        with page.expect_response(lambda response: response.url.endswith("/messages")
                                  and response.request.method == "POST"):
            page.locator("#submit-btn").click()

        status = page.locator("#chat-run-statuses .chat-run-status-row")
        expect(status).to_be_visible(timeout=10000)
        expect(status).to_contain_text("连接中断，重试中…", timeout=5000)
        expect(status.locator("button")).to_have_text("取消")
        assert page.locator("#chat-run-statuses").evaluate(
            "element => !document.querySelector('#chat-content').contains(element)")
        expect(page.locator("#chat-content")).not_to_contain_text("我看一下")
        expect(page.locator("#chat-content")).not_to_contain_text("正在处理")
        expect(page.locator("#chat-content .chat-pending-reply")).to_be_hidden()

        with page.expect_response(lambda response: response.url.endswith("/wait-status-run/cancel")):
            status.locator("button").click()
        expect(page.locator("#chat-content")).to_contain_text(
            "已取消，原有条件已保留。", timeout=5000,
        )
        expect(page.locator("#chat-run-statuses")).to_be_hidden()
        assert cancelled_runs and cancelled_runs[0]["conversation_id"] == "wait-status-test"
        context.close()
        browser.close()
