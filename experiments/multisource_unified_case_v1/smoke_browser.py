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
        assert page.title() == "智慧出行智能体"
        assert "多源道路信息" in page.locator("h1").inner_text()
        assert page.locator("#source-photo").evaluate("img => img.complete && img.naturalWidth > 0")
        assert page.locator(".source-card").count() == 4
        assert "武汉大学保卫部" in page.locator("#notice-publisher").inner_text()
        assert "12月19日" in page.locator("#notice-window").inner_text()
        assert "施工材料候选" in page.locator("#vision-label").inner_text()
        assert page.locator("#notice-link").get_attribute("href") == (
            "https://www.whu.edu.cn/info/5231/280604.htm")
        assert page.locator("#probe-roads").inner_text() == "31"
        assert page.locator("#probe-matched").inner_text() == "17"
        assert page.locator("#probe-edges").inner_text() == "221"
        assert page.locator("#case-table tr").count() == 4
        page_text = page.locator("body").inner_text()
        for excluded in ("途中核实", "查证", "最坏情况下多走 0 米"):
            assert excluded not in page_text

        expected = {
            "baseline": ("2,077.4 米", "5.0 分钟"),
            "construction": ("2,152.4 米", "5.2 分钟"),
            "traffic": ("2,077.4 米", "5.5 分钟"),
            "combined": ("2,152.4 米", "5.7 分钟"),
        }
        for name, values in expected.items():
            page.get_by_role("button", name={
                "baseline": "无约束", "construction": "施工封闭",
                "traffic": "交通缓行", "combined": "封闭与缓行",
            }[name]).click()
            assert page.locator("#distance").inner_text() == values[0]
            assert page.locator("#duration").inner_text() == values[1]
            assert page.locator(f'#case-table tr[data-case="{name}"]').get_attribute("class") == "selected"
        assert page.locator('#case-table tr[data-case="traffic"] td').nth(3).inner_text() == "不变"
        assert "增加 75 米" in page.locator("#case-explanation").inner_text()
        assert page.locator('#case-table tr[data-case="construction"] td').nth(3).inner_text() == "+75 米"
        assert page.locator("#construction-segment").evaluate("e => getComputedStyle(e).display") == "block"
        assert page.locator("#traffic-segment").evaluate("e => getComputedStyle(e).display") == "block"

        page.screenshot(path=str(SCREENSHOT_PATH), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        assert page.locator("#source-photo").evaluate("img => img.complete && img.naturalWidth > 0")
        assert not page_errors, page_errors
        assert not console_errors, console_errors
        browser.close()
    print("browser checks passed: local load, four source cards, official notice link, four route cases, delta labels, mobile width, no page/console errors")
    print(f"preview: {SCREENSHOT_PATH}")


if __name__ == "__main__":
    main()
