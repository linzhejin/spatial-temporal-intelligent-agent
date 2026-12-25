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
        page.get_by_text("查证哪个来源，取决于最坏情况下会多走多少").wait_for()
        page.get_by_role("button", name="剩 8 秒").click()
        assert "保留备选路线" in page.locator("#result").inner_text()
        assert "不安排临时查证" in page.locator("#result").inner_text()
        assert "321.3 米" in page.locator("#result").inner_text()
        page.get_by_role("button", name="剩 20 秒").click()
        assert "现场核实" in page.locator("#result").inner_text()
        assert "0.0 米" in page.locator("#result").inner_text()
        assert "按最坏多走距离" in page.locator("#comparison").inner_text()
        assert len(page.locator("#scenarios .card").all()) == 3
        page.screenshot(path=str(SCREENSHOT_PATH), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.locator("body").evaluate("e => e.scrollWidth <= window.innerWidth")
        assert not errors, errors
        print({"opened": PAGE_PATH.as_uri(), "scenario_cards": 3,
               "short_deadline": "contingency retained",
               "long_deadline": "field review selected", "mobile_overflow": False,
               "page_errors": errors, "screenshot": str(SCREENSHOT_PATH)})
        browser.close()


if __name__ == "__main__":
    main()
