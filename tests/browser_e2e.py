"""Browser end-to-end test of the live web demo (manual / CI-optional).

Feeds a synthetic hand video to Chromium/Edge as a *fake webcam*, then checks
that the in-browser Pyodide pipeline reports the expected finger counts.

    pip install playwright
    python tests/browser_e2e.py [--channel msedge|chrome] [--headed] [--screenshot out.png]
    python tests/browser_e2e.py --url https://komaljadhav34.github.io/HandSense/   # test the deployed site
"""
from __future__ import annotations

import argparse
import functools
import http.server
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "web")]
from build_site import build  # noqa: E402
from synthetic import background_frame, draw_hand, sensor_noise  # noqa: E402

SEQUENCE = [2, 5, 0, 3, 1, 4]      # finger counts shown after calibration
FPS, BG_SECONDS, SEG_SECONDS = 10, 8, 4


def write_y4m(path: Path) -> None:
    """Chromium's fake capture device plays (and loops) a .y4m file."""
    bg = background_frame()
    # fake webcam frames are shown mirrored by the app -> pre-mirror them
    frames = [sensor_noise(bg, i) for i in range(FPS * BG_SECONDS)]
    for n in SEQUENCE:
        frames += [sensor_noise(draw_hand(bg, n), 1000 + n * 100 + i)
                   for i in range(FPS * SEG_SECONDS)]
    h, w = frames[0].shape[:2]
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F{FPS}:1 Ip A1:1 C420jpeg\n".encode())
        for fr in frames:
            yuv = cv2.cvtColor(cv2.flip(fr, 1), cv2.COLOR_BGR2YUV_I420)
            f.write(b"FRAME\n")
            f.write(yuv.tobytes())


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="msedge")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--screenshot")
    ap.add_argument("--url", help="test a deployed site instead of a local build")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    tmp = Path(tempfile.mkdtemp(prefix="handsense_e2e_"))
    y4m = tmp / "hand.y4m"
    write_y4m(y4m)
    srv = None
    if args.url:
        url = args.url
    else:
        site = build(tmp / "_site")
        srv, port = serve(site)
        url = f"http://127.0.0.1:{port}/index.html"
    print(f"[e2e] testing {url}")
    errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=not args.headed, args=[
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={y4m}",
        ])
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        t0 = time.time()
        page.goto(url)
        page.wait_for_function("window.__handsense && window.__handsense.ready", timeout=180_000)
        print(f"[e2e] Pyodide + OpenCV ready in {time.time() - t0:.1f}s")
        print("[e2e] version:", page.inner_text("#version"))
        page.click("#startBtn")

        seen: list[str] = []
        deadline = time.time() + BG_SECONDS + SEG_SECONDS * len(SEQUENCE) + 10
        shot_taken = False
        while time.time() < deadline:
            phase = page.get_attribute("#state", "data-phase") or ""
            count = page.get_attribute("#count", "data-count") or ""
            val = count if phase == "hand" else phase
            if val and (not seen or seen[-1] != val):
                seen.append(val)
                print(f"[e2e] {time.time() - t0:6.1f}s  {val}")
            if args.screenshot and not shot_taken and count == "5":
                time.sleep(0.6)
                page.screenshot(path=args.screenshot)
                shot_taken = True
            time.sleep(0.1)
        stats = page.inner_text("#stats")
        browser.close()
    if srv:
        srv.shutdown()

    print("[e2e] stats:", stats)
    expected = [str(n) for n in SEQUENCE]
    # counts must appear in order (transitions may briefly show other values)
    it = iter(seen)
    ok = all(any(v == e for v in it) for e in expected) and "calibrating" in seen
    if errors:
        print("[e2e] browser errors:", *errors, sep="\n  ")
    print("[e2e] PASS" if ok and not errors else f"[e2e] FAIL expected {expected} in {seen}")
    return 0 if ok and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
