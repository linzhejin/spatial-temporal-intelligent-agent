"""Exercise the local HTML viewer in Chromium and capture a full-page preview."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "校园多源约束演示.html"
SCREENSHOT_PATH = ROOT / "viewer-preview.png"


def main() -> None:
    page_errors: list[str] = []
    console_errors: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.goto(HTML_PATH.as_uri(), wait_until="load")
        assert "校园出行案例" in page.title()
        assert page.locator("h1").inner_text().startswith("多源时空场景约束")
        assert page.locator("#source-photo").evaluate("img => img.complete && img.naturalWidth > 0")
        assert page.locator("#case-table tr").count() == 4
        assert page.locator("#source-lineage .lineage-chip").count() == 2
        assert "学府路" in page.locator("#merged-road").inner_text()

        expected = {
            "baseline": ("2,077.4 m", "5.0 分钟"),
            "construction": ("2,152.4 m", "5.2 分钟"),
            "traffic": ("2,077.4 m", "5.5 分钟"),
            "combined": ("2,152.4 m", "5.7 分钟"),
        }
        for name, values in expected.items():
            page.get_by_role("button", name={
                "baseline": "无约束", "construction": "仅施工",
                "traffic": "仅交通", "combined": "施工＋交通",
            }[name]).click()
            assert page.locator("#distance").inner_text() == values[0]
            assert page.locator("#duration").inner_text() == values[1]
        assert page.locator("#construction-segment").evaluate("e => getComputedStyle(e).display") == "block"
        assert page.locator("#traffic-segment").evaluate("e => getComputedStyle(e).display") == "block"

        page.get_by_role("button", name="播放决策过程").click()
        page.wait_for_timeout(4900)
        assert page.locator("#process-steps .step.active").count() == 1
        assert page.locator("#process-steps .step").nth(3).get_attribute("class") == "step active"
        assert "未确认" in page.locator("#playback-status").inner_text()
        page.get_by_role("button", name="重置").click()
        assert page.locator("#case-title").inner_text() == "施工＋交通"

        page.screenshot(path=str(SCREENSHOT_PATH), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        assert page.locator("#source-photo").evaluate("img => img.complete && img.naturalWidth > 0")
        assert not page_errors, page_errors
        assert not console_errors, console_errors
        browser.close()
    print("browser checks passed: file:// load, embedded image, four route choices, conditional playback/reset, mobile width, no page/console errors")
    print(f"preview: {SCREENSHOT_PATH}")


if __name__ == "__main__":
    main()
