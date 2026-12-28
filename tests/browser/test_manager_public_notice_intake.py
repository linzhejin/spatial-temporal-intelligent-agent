"""Opt-in browser check for the on-demand public notice intake button."""
from __future__ import annotations

import os
import threading
from urllib.parse import urlsplit

import networkx as nx
import pytest
from werkzeug.serving import make_server

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = sync_playwright = None


RUN_E2E = os.getenv("RUN_MANAGER_PUBLIC_NOTICE_E2E") == "1" and sync_playwright is not None


@pytest.mark.skipif(
    not RUN_E2E,
    reason="set RUN_MANAGER_PUBLIC_NOTICE_E2E=1 and install Playwright Chromium",
)
def test_manager_public_notice_button_registers_review_only_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("FLASK_ENV", "development")
    monkeypatch.setenv("ROAD_CONDITIONS_FILE", str(tmp_path / "road_conditions.json"))

    import config
    import api.routes as routes
    import api.road_clue_submission as submission
    from app import create_app
    from spatial import road_clues
    from spatial import road_conditions as rc

    monkeypatch.setattr(config, "ROAD_CONDITION_ADMIN_PASSWORD", "local-public-notice-e2e-only")
    monkeypatch.setattr(config, "ROAD_CONDITION_ADMIN_TOKEN", "")
    graph = nx.MultiDiGraph()
    graph.add_node(1, x=114.36, y=30.53)
    graph.add_node(2, x=114.361, y=30.53)
    graph.add_edge(1, 2, 0, length=100.0, highway="residential", name="自强大道")
    graph.add_edge(2, 1, 0, length=100.0, highway="residential", name="自强大道")
    conditions = tmp_path / "road_conditions.json"
    conditions.write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(rc, "_CONDITIONS_FILE", str(conditions))
    monkeypatch.setattr(rc, "_cache", None)
    monkeypatch.setattr(rc, "_cache_mtime", 0.0)
    monkeypatch.setattr(rc, "_cache_error", None)
    monkeypatch.setattr(road_clues, "_CLUES_FILE", str(tmp_path / "road_clues.json"))
    monkeypatch.setattr(routes, "_ensure_network", lambda: (graph, None))
    road_clues.reset_collect_attempts()

    candidate = {
        "kind": "official_notice", "summary": "校园道路施工临时管控通知",
        "raw_text": "武汉大学公开通知公告\n发布单位：保卫部\n\n自强大道施工临时管控。",
        "source_url": "https://www.whu.edu.cn/info/5231/280604.htm",
        "source_label": "武汉大学公开通知公告 / 保卫部",
        "source_tags": ["whu_public_notice", "public_page", "human_review_required"],
        "reported_at": "2026-12-17T10:32:00Z",
        "valid_from": "2026-12-18T23:00:00Z", "valid_to": "2026-12-20T10:00:00Z",
        "draft": {
            "name": "校园道路施工临时管控通知",
            "road_hint": "自强大道",
            "road_segments": [{
                "road_hint": "自强大道（南门路口—图书馆路口）",
                "start_location_hint": "南门路口",
                "end_location_hint": "图书馆路口",
            }],
            "binding_scope": "road_segment",
            "direction_hint": "由南向北",
            "validity_hint": "12月19日7:00至18:00",
        }, "edge_candidates": [],
        "confidence": 0.0, "need_human": True, "status": "reviewing",
    }
    monkeypatch.setattr(
        submission, "fetch_notice_candidates", lambda **_kwargs: [candidate],
    )

    app = create_app()
    app.config.update(TESTING=True)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page_errors = []
            page.on("pageerror", lambda error: page_errors.append(str(error)))

            def local_backend_only(route_request):
                if urlsplit(route_request.request.url).hostname in {"127.0.0.1", "localhost"}:
                    route_request.continue_()
                else:
                    route_request.abort()

            page.route("**/*", local_backend_only)
            page.goto(f"{base_url}/manager", wait_until="domcontentloaded")
            page.locator("#password").fill("local-public-notice-e2e-only")
            page.locator("#login-form button[type='submit']").click()
            expect(page.locator("#workspace")).to_be_visible(timeout=30000)
            page.locator('.workflow-nav a[href="#clue-workspace"]').click()
            page.locator("#clue-create > summary").click()

            page.locator("#clue-whu-notice-check").click()
            expect(page.locator("#clue-detail .clue-detail-head h3")).to_contain_text(
                "校园道路施工临时管控通知", timeout=30000
            )
            expect(page.locator("#clue-detail .clue-detail-head .event-status")).to_have_text(
                "已过期"
            )
            expect(page.locator("#clue-candidate-list .clue-candidate")).to_have_count(1)
            expect(page.locator("#clue-candidate-list")).to_contain_text("自强大道")
            expect(page.locator("#clue-detail .clue-road-segments h4")).to_have_text(
                "识别到的道路范围"
            )
            expect(page.locator("#clue-detail .clue-road-segments")).to_contain_text(
                "起点：南门路口"
            )
            expect(page.locator("#clue-detail .clue-road-segments")).to_contain_text(
                "终点：图书馆路口"
            )
            expect(page.locator("#clue-detail .clue-road-control-hints")).to_contain_text(
                "范围：道路路段"
            )
            expect(page.locator("#clue-detail .clue-road-control-hints")).to_contain_text(
                "方向原文：由南向北"
            )
            expect(page.locator("#clue-detail .clue-road-control-hints")).to_contain_text(
                "时间原文：12月19日7:00至18:00"
            )
            expect(page.locator("#clue-create-message")).to_contain_text("有效期已结束")

            page.locator("#clue-whu-notice-check").click()
            expect(page.locator("#clue-create-message")).to_contain_text("不会重复加入")
            assert not page_errors, page_errors
            assert road_clues.list_clues(kind="official_notice")[0]["need_human"] is True
            assert rc.list_conditions(include_inactive=True, strict=True) == []
            browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
