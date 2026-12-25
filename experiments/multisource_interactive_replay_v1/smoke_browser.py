"""Exercise the local, file:// replay in headless Chromium."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "多源时空场景回放.html"
SMOKE_SUMMARY_PATH = HERE / "browser_smoke_summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    if not HTML_PATH.is_file():
        raise SystemExit("Replay is missing; run build_replay.py first.")

    page_errors: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.goto(HTML_PATH.as_uri(), wait_until="load")
        if not page.url.startswith("file://"):
            raise AssertionError("The replay did not open directly from a local file")
        page.locator("#network-path").wait_for()
        if len(page.locator("#network-path").get_attribute("d") or "") < 1000:
            raise AssertionError("The embedded campus graph did not render")
        if page.locator("#case-title").inner_text() != "独立来源经人工确认封闭":
            raise AssertionError("The main simulated review case is not selected on open")
        if page.locator("#route-distance").inner_text() != "2,320.6":
            raise AssertionError("The adopted-closure route distance differs from generated data")
        if "321.3 m" not in page.locator("#route-delta").inner_text():
            raise AssertionError("The route detour delta is not shown")
        if page.locator("#target-path").evaluate("el => el.style.display") != "block":
            raise AssertionError("The adopted closure corridor is not visible")

        overview = page.locator("#source-overview")
        if not overview.evaluate("element => element.open"):
            raise AssertionError("The source and method overview should be visible on first open")
        for phrase in (
            "校园通知与公开网页", "管理登记与现场报告",
            "现场影像识别", "外部交通与天气",
            "本页的登记内容为模拟输入", "历史校园照片",
            "查看公告原文", "查看通知到路线的项目回放",
            "查看管理登记接口的模拟回放",
            "有效时间", "相同链接按一份来源处理",
            "已确认并采纳的封闭", "增加驾车成本",
            "独立路线影响尚未隔离", "路线分叉前按核实结果切换",
        ):
            if phrase not in overview.inner_text():
                raise AssertionError(f"Source overview is missing: {phrase}")
        if page.locator(".source-card").count() != 4:
            raise AssertionError("The overview must show four concrete source directions")
        method_demo = page.get_by_role(
            "link", name="打开算法对照演示：来源选择怎样改变路线判断"
        )
        method_demo_path = (HERE / "../decision_relevant_source_scheduler_v1/index.html").resolve()
        if not method_demo_path.is_file():
            raise AssertionError("The route-decision source scheduling demo is missing")
        method_demo.click()
        if "路线决策选择查证来源" not in page.title():
            raise AssertionError("The route-decision source scheduling demo did not open")
        page.go_back(wait_until="load")
        if page.locator(".source-grid").evaluate(
                "element => getComputedStyle(element).gridTemplateColumns.split(' ').length") != 4:
            raise AssertionError("The four source directions did not render as four desktop columns")
        for href in (
            "../multisource_unified_case_v1/校园多源约束演示.html",
            "../amap_readonly_probe_v3/observed_summary.json",
            "../whu_official_notice_current_graph_replay_v1/summary.json",
        ):
            linked_material = (HERE / href).resolve()
            if not linked_material.is_file():
                raise AssertionError(f"A referenced source demonstration is missing: {href}")
        page.get_by_role("link", name="打开真实照片与模型输出样例").click()
        if "场景约束" not in page.title():
            raise AssertionError("The image-source link did not open its local model example")
        page.go_back(wait_until="load")
        page.get_by_role("link", name="查看接口实测摘要").click()
        if page.locator("body").inner_text().find("roads_count") < 0:
            raise AssertionError("The traffic-source link did not open its sanitized probe summary")
        page.go_back(wait_until="load")
        page.get_by_role("link", name="查看管理登记接口的模拟回放").click()
        if "场景约束" not in page.title():
            raise AssertionError("The management intake link did not open its demo replay")
        page.go_back(wait_until="load")
        notice_link = page.get_by_role("link", name="查看公告原文")
        if notice_link.get_attribute("href") != "https://www.whu.edu.cn/info/5231/280604.htm":
            raise AssertionError("The official notice source link is incorrect")
        if page.locator(".method-box").count() != 3:
            raise AssertionError("The event model, route gate, and execution method are not all visible")
        scheduler_text = page.locator("#source-scheduler-stages").inner_text()
        if "下一步查询：武汉大学公开通知" not in scheduler_text:
            raise AssertionError("The source scheduler did not render its computed first choice")
        if "下一步查询：公开网页" not in scheduler_text:
            raise AssertionError("The source scheduler did not render its computed second source")
        if "第二份来源材料" not in scheduler_text or "additional_source_material" in scheduler_text:
            raise AssertionError("The source scheduler exposed an internal fact label")
        if "自动来源没有可补字段" not in scheduler_text:
            raise AssertionError("The source scheduler did not render its manual fallback")
        for phrase in (
            "提交校方通知原文", "提交现场情况", "道路名、路口或准确位置",
            "现场或通知明确写出的道路状态",
            "待核材料", "不会自动改变路线",
        ):
            if phrase not in scheduler_text:
                raise AssertionError(f"The source scheduler is missing its manual intake detail: {phrase}")
        if "management_registry" in scheduler_text:
            raise AssertionError("The source scheduler exposed an administrator-only intake option")
        if args.screenshot:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(args.screenshot), full_page=True)
        overview.locator("summary").click()
        if overview.evaluate("element => element.open"):
            raise AssertionError("The source overview did not collapse")
        page.set_viewport_size({"width": 390, "height": 844})
        overview.locator("summary").click()
        if page.locator(".source-grid").evaluate(
                "element => getComputedStyle(element).gridTemplateColumns.split(' ').length") != 1:
            raise AssertionError("The source overview did not collapse to one column on mobile")
        if page.locator(".scheduler-stages").evaluate(
                "element => getComputedStyle(element).gridTemplateColumns.split(' ').length") != 1:
            raise AssertionError("The source scheduler did not collapse to one column on mobile")
        if page.evaluate("document.documentElement.scrollWidth > window.innerWidth"):
            raise AssertionError("The mobile source overview causes horizontal overflow")
        overview.locator("summary").click()
        page.set_viewport_size({"width": 1440, "height": 1000})
        page.get_by_role("button", name="上一步").click()
        if page.locator("#status-chip").inner_text() != "来源已核 · 道路仍待核":
            raise AssertionError("Source review incorrectly changed the road state")
        if page.locator("#independent-count").inner_text() != "2":
            raise AssertionError("Independent source count is not visible after review")

        page.locator('[data-scenario="forwarded"]').click()
        if page.locator("#case-title").inner_text() != "同一通知被转发":
            raise AssertionError("The forwarded-message scenario did not switch")
        if page.locator("#lineage-count").inner_text() != "1":
            raise AssertionError("A forwarded message was counted as another source lineage")
        if page.locator("#independent-count").inner_text() != "0":
            raise AssertionError("A forwarded message was counted as independent evidence")

        page.locator('[data-scenario="conflict"]').click()
        if page.locator("#status-chip").inner_text() != "转人工复核":
            raise AssertionError("Conflicting source facts did not stop for manual review")
        if page.locator("#route-distance").inner_text() != "1,999.3":
            raise AssertionError("Conflicting source facts changed the verified baseline route")
        if page.locator("#target-path").evaluate("el => el.style.display") != "block":
            raise AssertionError("The disputed road candidate is not visible for manual review")

        page.locator('[data-scenario="expired"]').click()
        if page.locator("#route-distance").inner_text() != "1,999.3":
            raise AssertionError("An expired event changed the baseline route")
        if page.locator("#target-path").evaluate("el => el.style.display") != "none":
            raise AssertionError("The expired event is still drawn as an active constraint")
        page.get_by_role("button", name="重置本情形").click()
        if page.locator("#step-number").inner_text() != "阶段 1 / 3":
            raise AssertionError("Reset did not return to the first step")

        page.locator('[data-scenario="single"]').click()
        page.get_by_role("button", name="从头播放").click()
        page.wait_for_timeout(1500)
        if page.locator("#step-number").inner_text() == "阶段 1 / 3":
            raise AssertionError("Step playback did not advance")
        page.get_by_role("button", name="暂停播放").click()
        if page_errors:
            raise AssertionError("Browser page errors: " + "; ".join(page_errors))
        browser.close()

    result = {
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "html_sha256": hashlib.sha256(HTML_PATH.read_bytes()).hexdigest(),
        "opened_from_file_url": True,
        "checks": [
            "embedded graph and computed detour rendered",
            "source review did not independently close a road",
            "forwarded message stayed one lineage",
            "conflicting source directions stopped before changing the route",
            "expired event returned to the baseline route",
            "reset and playback controls advanced",
            "four source directions and their real/simulated evidence boundaries are visible",
            "public notice, management, image, and traffic evidence links are available",
            "common event fields, route gates, and conditional execution are visible",
            "source scheduler displays computed selection and manual fallback",
            "route-decision source scheduler opens from the main replay page",
            "source overview stacks cleanly on mobile",
        ],
        "page_errors": page_errors,
    }
    temporary_path = SMOKE_SUMMARY_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(SMOKE_SUMMARY_PATH)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
