#!/usr/bin/env python3
"""
Record the README demo GIF and stills of trustyfile on the sample invoice.

Uses Playwright to:
1. Start the website (uvicorn src.web.app:app) as a subprocess
2. Save the README stills (docs/screenshots/preview.png, verdict.png)
3. Open the landing page and click "Try it with an example" (/demo)
4. Show the verdict, move the before/after bar, scroll through the results
5. Assemble the screenshots into docs/demo.gif with ffmpeg

The GIF is built from screenshots, not from a screen recording: Playwright's
video is lossy, so frames that should be identical differ by noise and the
GIF cannot reuse them (it came out three times bigger). Each screenshot is
held on screen for a set time instead.

Prerequisites:
    pip install playwright
    playwright install chromium
    sudo apt install ffmpeg  (or brew install ffmpeg on macOS)

Usage:
    python scripts/record_demo.py
"""

import shutil
import subprocess
import sys
import time
import signal
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent
# The sample invoice the landing page offers ("Try it with an example"),
# committed with the site, so the demo needs nothing from samples/.
DEMO_PDF = ROOT / "public" / "static" / "demo" / "facture-exemple.pdf"
OUTPUT_GIF = ROOT / "docs" / "demo.gif"
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"
FRAMES_DIR = ROOT / "docs" / "_frames_tmp"
APP_PORT = 8502  # Use a non-default port to avoid conflicts
VIEWPORT = {"width": 1200, "height": 1000}  # tall enough for the whole preview card
PHONE = {"width": 390, "height": 844}
GIF_WIDTH = 1000


def check_prerequisites() -> None:
    """Verify that Playwright and ffmpeg are installed before starting."""
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        print("ERROR: Playwright not installed.")
        print("  pip install playwright && playwright install chromium")
        sys.exit(1)

    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg not found.")
        print("  Ubuntu/Debian: sudo apt install ffmpeg")
        print("  macOS: brew install ffmpeg")
        sys.exit(1)


def wait_for_server(url: str, timeout: int = 30) -> bool:
    """
    Poll a URL until it responds (or timeout).

    Args:
        url: The URL to check.
        timeout: Max seconds to wait.

    Returns:
        True if the server responded, False if timed out.
    """
    import urllib.request
    import urllib.error

    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.5)
    return False


def set_compare(page, percent: float) -> None:
    """
    Put the results page's before/after bar at `percent`.

    The bar is an invisible range input over the preview; app.js turns its
    `input` event into the --pos that clips the original layer.

    Args:
        page: Playwright page showing a results page with a recovered version.
        percent: 0 (received page only) to 100 (original only).
    """
    page.evaluate(
        """(percent) => {
            const range = document.querySelector('.tf-ba-range');
            range.value = percent;
            range.dispatchEvent(new Event('input'));
        }""",
        percent,
    )


def compare_value(page) -> float:
    """Current position of the before/after bar, in percent."""
    return float(page.evaluate("document.querySelector('.tf-ba-range').value"))


def take_screenshots(browser, app_url: str) -> None:
    """
    Save the README's two stills of the sample invoice's results page.

    preview.png: the page as received (bar all the way left), with the
    retyped total and the changed date boxed and numbered.
    verdict.png: the top of the page on a phone, down to the key facts.

    Args:
        browser: A launched Playwright browser.
        app_url: Base URL of the running site.
    """
    print("Taking the README screenshots...")
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    context = browser.new_context(viewport=VIEWPORT, device_scale_factor=2)
    page = context.new_page()
    page.goto(f"{app_url}/demo?lang=en", wait_until="networkidle")
    set_compare(page, 0)
    # At 0% the bar and its labels would still sit on the page's edges.
    page.add_style_tag(content=".tf-ba-bar, .tf-ba-label { display: none; }")

    # The sample is one short page: keep its top, where the text is.
    preview = page.locator(".tf-preview").bounding_box()
    page.screenshot(
        path=str(SCREENSHOT_DIR / "preview.png"), full_page=True,
        clip={"x": preview["x"], "y": preview["y"],
              "width": preview["width"], "height": preview["height"] * 0.56},
    )

    page.set_viewport_size(PHONE)
    facts = page.locator(".tf-facts").bounding_box()
    page.screenshot(
        path=str(SCREENSHOT_DIR / "verdict.png"), full_page=True,
        clip={"x": 0, "y": 0, "width": PHONE["width"], "height": facts["y"] + facts["height"] + 16},
    )
    context.close()


class FrameRecorder:
    """
    Collect screenshots, each with how long the GIF shows it.

    Example:
        rec = FrameRecorder(page, FRAMES_DIR)
        rec.shot(2.0)        # the current screen, held two seconds
        rec.write_gif(out)   # frames + durations -> GIF
    """

    def __init__(self, page, frames_dir: Path):
        self.page = page
        self.frames_dir = frames_dir
        self.frames: list[tuple[Path, float]] = []

    def shot(self, hold: float) -> None:
        """Screenshot the viewport and keep it on screen for `hold` seconds."""
        path = self.frames_dir / f"{len(self.frames):04d}.png"
        self.page.screenshot(path=str(path))
        self.frames.append((path, hold))

    def write_gif(self, output: Path) -> None:
        """
        Assemble the frames into a looping GIF, in two ffmpeg passes.

        The concat demuxer reads each frame with its own duration; pass 1
        builds one palette for the whole GIF, pass 2 maps the frames onto it
        and, with diff_mode=rectangle, re-encodes only what changed.

        Args:
            output: Path of the GIF to write.
        """
        listing = self.frames_dir / "frames.txt"
        lines = [f"file '{path.name}'\nduration {hold}" for path, hold in self.frames]
        # The concat demuxer ignores the last duration unless the file repeats.
        lines.append(f"file '{self.frames[-1][0].name}'")
        listing.write_text("\n".join(lines) + "\n")

        palette = self.frames_dir / "palette.png"
        source = ["-f", "concat", "-safe", "0", "-i", str(listing)]
        scale = f"scale={GIF_WIDTH}:-1:flags=lanczos"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", *source,
             "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", *source, "-i", str(palette),
             "-lavfi", f"{scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
             "-fps_mode", "vfr", "-loop", "0", str(output)],
            check=True,
        )


def record_gif(browser, app_url: str) -> None:
    """
    Play the demo story in the browser and save it as docs/demo.gif.

    Args:
        browser: A launched Playwright browser.
        app_url: Base URL of the running site.
    """
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
    FRAMES_DIR.mkdir(parents=True)
    context = browser.new_context(viewport=VIEWPORT)
    page = context.new_page()
    rec = FrameRecorder(page, FRAMES_DIR)

    # The landing page, in English (the README is in English)
    print("Opening the landing page...")
    page.goto(f"{app_url}/en", wait_until="networkidle")
    rec.shot(2.5)

    # "Try it with an example" opens /demo behind the loading splash. The
    # sample answers too fast to catch the splash, so the click is held back
    # (app.js still raises the splash), then the link is followed.
    print("Opening the sample invoice...")
    demo_link = page.locator(".tf-demo-cta")
    demo_link.evaluate("a => a.addEventListener('click', e => e.preventDefault(), {once: true})")
    demo_link.click()
    page.wait_for_selector("#tf-splash")
    rec.shot(0.8)
    page.goto(app_url + demo_link.get_attribute("href"), wait_until="networkidle")
    page.wait_for_selector("#tf-feedback")
    # The verdict and the key facts, then down to the preview
    rec.shot(3.5)
    scroll_pos = 0
    preview_top = page.locator(".tf-doc").bounding_box()["y"] - 24
    while scroll_pos < preview_top:
        scroll_pos = min(scroll_pos + 100, preview_top)
        page.evaluate(f"window.scrollTo(0, {scroll_pos})")
        rec.shot(0.1)
    rec.shot(1.5)

    # The before/after bar: all the way left shows the page as received
    # (both boxes), all the way right the original version recovered from
    # the file (the 1 025,00 EUR total).
    print("Moving the before/after bar...")
    for target in (0, 100, 40):
        start = compare_value(page)
        steps = 10
        for i in range(1, steps + 1):
            set_compare(page, start + (target - start) * i / steps)
            rec.shot(0.08)
        rec.shot(1.8)

    # Down to the modification history and file properties, then back up.
    print("Scrolling through results...")
    max_scroll = page.evaluate("document.documentElement.scrollHeight - window.innerHeight")
    while scroll_pos < max_scroll:
        scroll_pos = min(scroll_pos + 100, max_scroll)
        page.evaluate(f"window.scrollTo(0, {scroll_pos})")
        rec.shot(0.12)
    rec.shot(3)
    while scroll_pos > 0:
        scroll_pos = max(scroll_pos - 250, 0)
        page.evaluate(f"window.scrollTo(0, {scroll_pos})")
        rec.shot(0.1)
    rec.shot(2)
    context.close()

    print(f"Converting {len(rec.frames)} frames to GIF: {OUTPUT_GIF}")
    rec.write_gif(OUTPUT_GIF)
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)


def record_demo() -> None:
    """Start the app, save the stills and the GIF, stop the app."""
    check_prerequisites()

    # The landing page offers the demo only when the sample exists.
    if not DEMO_PDF.exists():
        print(f"Demo PDF not found at {DEMO_PDF}")
        print("Run: python scripts/make_demo_invoice.py")
        sys.exit(1)

    print("Starting the app...")
    app_proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "src.web.app:app",
            "--port", str(APP_PORT),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    app_url = f"http://localhost:{APP_PORT}"

    try:
        print(f"Waiting for the app at {app_url}...")
        if not wait_for_server(app_url):
            print("ERROR: the app did not start within 30 seconds.")
            sys.exit(1)

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            take_screenshots(browser, app_url)
            record_gif(browser, app_url)
            browser.close()

        gif_size_mb = OUTPUT_GIF.stat().st_size / (1024 * 1024)
        print(f"Demo GIF created: {OUTPUT_GIF} ({gif_size_mb:.1f} MB)")
    finally:
        print("Stopping the app...")
        app_proc.send_signal(signal.SIGTERM)
        app_proc.wait(timeout=10)


if __name__ == "__main__":
    record_demo()
