"""Drive the running Streamlit app with Playwright (installed Chrome) and screenshot it.

    .cache\\uitest-venv\\Scripts\\python.exe tools\\ui_smoke_test.py <out_dir> [--enhance]

Needs the app running on http://localhost:8501 and Playwright in a separate venv
(``pip install playwright``); it uses the system Chrome, no browser download.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
do_enhance = "--enhance" in sys.argv
width = 1500
for a in sys.argv:
    if a.startswith("--width="):
        width = int(a.split("=")[1])

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": width, "height": 1100}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto("http://localhost:8501", wait_until="networkidle")
    page.get_by_text("Audio Enhancer").first.wait_for(timeout=30000)
    time.sleep(2)
    page.screenshot(path=str(out / "1_start.png"), full_page=True)

    page.get_by_role("tab", name="Use a file on this PC").click()
    page.get_by_role("button", name="Open file").click()
    page.locator(".props").wait_for(timeout=120000)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stSpinner\"]')", timeout=120000)
    time.sleep(3)
    page.screenshot(path=str(out / "2_loaded.png"), full_page=True)

    if do_enhance:
        page.get_by_role("button", name="Enhance audio").click()
        page.get_by_text("What changed").wait_for(timeout=900000)
        time.sleep(4)
        page.screenshot(path=str(out / "3_result.png"), full_page=True)
        # exercise the A/B player: switch to Enhanced inside the component iframe
        frame = next((f for f in page.frames if f.url.startswith("about:srcdoc") or "srcdoc" in f.url), None)
        if frame is None:
            frames = [f for f in page.frames if f != page.main_frame]
            frame = frames[-1] if frames else None
        if frame is not None:
            frame.get_by_role("button", name="Enhanced").click()
            frame.locator("canvas").click(position={"x": 400, "y": 60})
            time.sleep(1)
            page.screenshot(path=str(out / "4_player_enhanced.png"), full_page=False)
            print("player state:", frame.evaluate("() => document.getElementById('time').textContent"))
        page.get_by_role("button", name="Create enhanced video").click()
        page.get_by_text("Video stream copied without re-encoding").wait_for(timeout=120000)
        time.sleep(1)
        page.screenshot(path=str(out / "5_export.png"), full_page=True)
    print("console/page errors:", errors or "none")
    browser.close()
