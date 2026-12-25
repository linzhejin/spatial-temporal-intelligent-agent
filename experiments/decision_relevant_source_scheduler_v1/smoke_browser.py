from pathlib import Path

from playwright.sync_api import sync_playwright


HERE = Path(__file__).resolve().parent
PAGE_PATH = HERE / "index.html"
SCREENSHOT_PATH = HERE / "decision_scheduler_smoke.png"


def main() -> None:
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(PAGE_PATH.as_uri(), wait_until="load")
        page.get_by_text("来源查证要看它能否改变路线判断").wait_for()
        assert len(page.locator("#sources .card").all()) == 4
        page.get_by_role("button", name="8 秒").click()
        assert "保留条件路线和备选" in page.locator("#result").inner_text()
        assert "321.3 米" in page.locator("#result").inner_text()
        page.get_by_role("button", name="16 秒").click()
        assert "保留条件路线和备选" in page.locator("#result").inner_text()
        page.get_by_role("button", name="20 秒").click()
        assert "多轮查证已安排" in page.locator("#result").inner_text()
        assert "查询公开通知检索" in page.locator("#result").inner_text()
        assert "查询现场核实" in page.locator("#result").inner_text()
        assert "最坏查询路径 17 秒，共 2 次查询" in page.locator("#result").inner_text()
        assert "最坏多走距离降到 0" in page.locator("#comparison").inner_text()
        assert len(page.locator("#result .policy-node").all()) == 2
        assert len(page.locator("#scenarios .card").all()) == 3
        page.screenshot(path=str(SCREENSHOT_PATH), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.locator("body").evaluate("e => e.scrollWidth <= window.innerWidth")
        assert not errors, errors
        print({"opened": PAGE_PATH.as_uri(), "scenario_cards": 3, "source_directions": 4,
               "short_deadline": "contingency retained",
               "medium_deadline": "contingency retained",
               "long_deadline": "notice then conditional field review", "mobile_overflow": False,
               "page_errors": errors, "screenshot": str(SCREENSHOT_PATH)})
        browser.close()


if __name__ == "__main__":
    main()
