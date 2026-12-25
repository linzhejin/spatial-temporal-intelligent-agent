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
        if overview.evaluate("element => element.open"):
            raise AssertionError("The source overview should stay collapsed at first")
        overview.locator("summary").click()
        for phrase in (
            "公开网页与武汉大学通知", "管理登记、现场上报与影像",
            "高德机动车交通", "识别相同链接并复核转载关系",
            "高德交通没有参与这条步行路线计算", "路线事实缺口调度",
            "先比新增字段数，再比时限", "两份材料也不自动视为独立来源",
        ):
            if phrase not in overview.inner_text():
                raise AssertionError(f"Source overview is missing: {phrase}")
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
            "source overview distinguishes autonomous, submitted and traffic inputs",
            "source scheduler displays computed selection and manual fallback",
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
