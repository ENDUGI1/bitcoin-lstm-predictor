"""Open the dashboard the way a visitor would, and wake it if it is asleep.

    python scripts/keep_awake.py                    # Chrome, as on GitHub Actions
    python scripts/keep_awake.py --channel msedge   # another installed browser

Streamlit Community Cloud puts an app to sleep after 12 hours without a
visitor. A plain HTTP request only reaches the login redirect in front of the
app, so this uses a real browser.

Exits 1 when the dashboard doesn't come up, so the failed run shows in GitHub.
"""
import argparse
import sys
import time

from playwright.sync_api import Page, sync_playwright

URL = "https://btc-predict-lstm-057.streamlit.app/"
WAKE_BUTTON = "Yes, get this app back up!"
APP_READY = '[data-testid="stMarkdownContainer"]'  # the app has drawn its first text
TIMEOUT_SECONDS = 240  # a cold start installs the app's dependencies


def dashboard_is_up(page: Page) -> bool:
    # Streamlit Cloud serves the app inside a frame of the page.
    return any(frame.locator(APP_READY).count() for frame in page.frames)


def visit(page: Page) -> bool:
    """True once the dashboard shows, pressing the wake button on the way if needed."""
    page.goto(URL, wait_until="domcontentloaded")
    wake = page.get_by_role("button", name=WAKE_BUTTON)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    pressed = False
    while time.monotonic() < deadline:
        if dashboard_is_up(page):
            return True
        if not pressed and wake.count():
            print("Asleep; waking it up")
            wake.click()
            pressed = True
        page.wait_for_timeout(2000)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--channel", default="chrome", help="installed browser to use")
    args = parser.parse_args()

    started = time.monotonic()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        up = visit(browser.new_page())
        browser.close()
    print(f"Dashboard {'is up' if up else 'did not come up'} after {time.monotonic() - started:.0f} s")
    return 0 if up else 1


if __name__ == "__main__":
    sys.exit(main())
