"""Capture screenshots of every dashboard page (used for the README). Requires a running app.

Usage: python tools/screenshot_app.py [--url http://localhost:8501] [--out docs/screenshots]
"""

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["Executive Overview", "Review Analyzer", "Decision Intelligence", "AI Reliability", "Research Lab"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument(
        "--analyze",
        default="Great battery life, but the trackpad stopped working after two weeks. It is way too expensive.",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    errors = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("text=STRATOS", timeout=60000)
        for name in PAGES:
            page.get_by_text(name, exact=True).first.click()
            page.wait_for_timeout(2500)
            if name == "Review Analyzer":
                page.wait_for_selector("textarea", timeout=120000)  # first visit loads the checkpoint
                page.locator("textarea").first.fill(args.analyze)
                page.get_by_role("button", name="Analyse").click()
                page.wait_for_selector("text=Inference time", timeout=120000)
                page.wait_for_timeout(2000)
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(1500)
            exc = page.locator("[data-testid='stException']").count()
            errors += exc
            fname = out / f"{PAGES.index(name) + 1}_{name.lower().replace(' ', '_')}.png"
            page.screenshot(path=str(fname), full_page=True)
            print(f"{name}: screenshot {fname} exceptions={exc}")
        browser.close()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
