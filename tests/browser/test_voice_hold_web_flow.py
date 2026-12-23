"""Browser integration for held speech across recognition pauses."""
from __future__ import annotations

import json
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from tests.browser.test_strategy_and_food_paging import static_site  # noqa: F401


def test_voice_button_keeps_listening_and_submits_segments_after_release(static_site):  # noqa: F811
    messages = []

    def respond(route, data):
        route.fulfill(status=200, content_type="application/json; charset=utf-8",
                      body=json.dumps({"data": data}, ensure_ascii=False))

    def handle(route):
        request = route.request
        url = urlsplit(request.url)
        if url.hostname not in {"127.0.0.1", "localhost"}:
            route.abort()
        elif url.path == "/api/conversations" and request.method == "POST":
            respond(route, {"conversation_id": "voice-test-conversation"})
        elif url.path.endswith("/messages") and request.method == "POST":
            messages.append(request.post_data_json)
            respond(route, {"run_id": f"voice-test-run-{len(messages)}"})
        elif url.path.startswith("/api/runs/"):
            run_number = len(messages)
            respond(route, {
                "run_id": f"voice-test-run-{run_number}",
                "task_id": f"voice-test-task-{run_number}",
                "current_task_revision": run_number,
                "status": "completed",
                "events": [],
                "result": {"task_type": "chat", "response_kind": "chat", "reply": "已收到。"},
            })
        elif url.path == "/api/road-conditions":
            respond(route, {"count": 0, "conditions": [], "active_event_version": "voice-test"})
        elif url.path.startswith("/api/"):
            respond(route, {})
        else:
            route.continue_()

    fake_recognizer = """
      window.__fakeRecognizers = [];
      window.SpeechRecognition = function () {
        this.start = () => { if (this.onstart) this.onstart(); };
        this.stop = () => { this.stopped = true; };
        this.abort = () => { this.aborted = true; };
        window.__fakeRecognizers.push(this);
      };
    """

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
        context.add_init_script("localStorage.setItem('whu_welcome_seen', 'true');")
        context.add_init_script(fake_recognizer)
        page = context.new_page()
        page.route("**/*", handle)
        page.goto(static_site, wait_until="domcontentloaded")

        voice_button = page.locator("#voice-btn")
        bounds = voice_button.bounding_box()
        assert bounds is not None
        x, y = bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.wait_for_function("window.__fakeRecognizers.length === 1")
        expect(page.locator(".voice-hold-card.show")).to_be_visible()

        page.evaluate("""() => {
          const result = {isFinal: true, 0: {transcript: '去图书馆'}};
          window.__fakeRecognizers[0].onresult({resultIndex: 0, results: [result]});
          window.__fakeRecognizers[0].onerror({error: 'no-speech'});
          window.__fakeRecognizers[0].onend();
        }""")
        page.wait_for_function("window.__fakeRecognizers.length === 2")
        expect(page.locator(".voice-hold-card.show")).to_be_visible()
        expect(page.locator("#nl-input")).to_have_value("去图书馆")

        page.evaluate("""() => {
          const result = {isFinal: true, 0: {transcript: '再去樱顶'}};
          window.__fakeRecognizers[1].onresult({resultIndex: 0, results: [result]});
        }""")
        expect(page.locator("#nl-input")).to_have_value("去图书馆再去樱顶")
        with page.expect_response(
                lambda response: response.url.endswith("/messages")
                and response.request.method == "POST") as message_response:
            page.mouse.up()
            page.evaluate("window.__fakeRecognizers[1].onend()")
        page.wait_for_function("document.querySelector('#chat-content .chat-bubble-user') !== null")
        expect(page.locator("#chat-content .chat-bubble-user").last).to_contain_text("去图书馆再去樱顶")
        assert message_response.value.status == 200
        assert len(messages) == 1
        assert messages[0]["query"] == "去图书馆再去樱顶"

        browser.close()
