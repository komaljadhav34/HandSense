"""Live finger-counting / gesture-recognition application."""
from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import numpy as np

from . import __version__
from .camera import SourceError, VideoSource
from .config import LABEL_MAP_PATH, MODEL_PATH, Settings
from .pipeline import FrameResult, HandPipeline

log = logging.getLogger("handsense")

MAIN_WIN = "HandSense - Finger Counter"
DEBUG_WIN = "HandSense - Segmentation"

GREEN, RED, ORANGE = (0, 220, 0), (0, 0, 220), (0, 165, 255)
BLUE, WHITE, DARK = (255, 128, 0), (255, 255, 255), (30, 30, 30)
YELLOW, GRAY = (0, 230, 230), (180, 180, 180)
FONT = cv2.FONT_HERSHEY_SIMPLEX  # Hershey fonts are ASCII-only: keep text ASCII.


# ──────────────────────────────────────────────────────────────────────────────
# Drawing
# ──────────────────────────────────────────────────────────────────────────────

def draw_text(img, txt, org, scale=0.6, colour=WHITE, thick=1):
    # dark outline keeps text readable on any background
    cv2.putText(img, txt, org, FONT, scale, DARK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, colour, thick, cv2.LINE_AA)


def render(frame: np.ndarray, res: FrameResult, threshold: int, show_debug: bool,
           fps: float, mode: str) -> np.ndarray:
    out = frame.copy()
    r = res.roi
    h, w = out.shape[:2]
    label_y = max(r.top - 15, 45)

    if res.phase == "calibrating":
        by0, by1 = min(r.bottom + 10, h - 30), min(r.bottom + 26, h - 14)
        cv2.rectangle(out, (r.left, by0), (r.right, by1), DARK, -1)
        cv2.rectangle(out, (r.left, by0),
                      (r.left + int(r.width * res.progress), by1), GREEN, -1)
        draw_text(out, f"Learning background... {int(res.progress * 100)}%",
              (r.left, max(r.top - 35, 45)), 0.6, ORANGE, 2)
        draw_text(out, "Keep hands OUT of the blue box", (r.left, max(r.top - 12, 65)),
              0.55, ORANGE, 1)
    elif res.phase == "no_hand":
        draw_text(out, "No hand in box", (r.left, label_y), 0.75, ORANGE, 2)
    else:
        off = np.array([r.left, r.top])
        cv2.drawContours(out, [res.contour + off], -1, GREEN, 2)
        for (tx, ty) in res.raw.fingertips:
            cv2.circle(out, (tx + r.left, ty + r.top), 9, RED, -1)
            cv2.circle(out, (tx + r.left, ty + r.top), 10, WHITE, 2)
        if mode == "cnn" and res.label is not None:
            draw_text(out, f"{res.label} ({res.confidence * 100:.0f}%)",
                  (r.left, label_y), 1.2, YELLOW, 3)
        else:
            draw_text(out, f"Count: {res.count}", (r.left, label_y), 1.5, YELLOW, 3)

    cv2.rectangle(out, (r.left, r.top), (r.right, r.bottom), BLUE, 2)
    draw_text(out, f"mode={mode} thr={threshold} dbg={'ON' if show_debug else 'OFF'}  "
               "r=reset +/-=thr d=debug q=quit", (10, 20), 0.42, (51, 255, 51))
    draw_text(out, f"FPS {fps:.1f}", (10, h - 12), 0.5, GRAY)
    return out


def window_closed(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.threshold is not None:
        settings.seg_threshold = args.threshold
    if args.bg_frames is not None:
        settings.bg_frames = args.bg_frames

    classifier = None
    if args.mode == "cnn":
        from .cnn import GestureClassifier, ModelNotAvailable
        try:
            classifier = GestureClassifier(args.model, args.labels)
        except ModelNotAvailable as exc:
            log.error("%s", exc)
            return 2

    pipeline = HandPipeline(settings, classifier)
    source_arg = args.source if args.source is not None else args.camera
    try:
        source = VideoSource(source_arg, max_failures=settings.max_consecutive_read_failures,
                             reconnect_attempts=settings.reconnect_attempts)
    except SourceError as exc:
        log.error("%s", exc)
        return 1

    show_debug = not args.no_debug and not args.headless
    fps, t_prev, n = 0.0, time.perf_counter(), 0
    last_reported = object()
    log.info("Running (mode=%s). Keep hands out of the box during calibration.", args.mode)
    if not args.headless:
        log.info("Keys: r=reset  +/-=threshold  d=debug  q/Esc=quit")

    try:
        while args.max_frames is None or n < args.max_frames:
            try:
                frame = source.read()
            except SourceError as exc:
                log.error("%s", exc)
                return 1
            if frame is None:
                log.info("End of video stream.")
                break
            n += 1
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            res = pipeline.process(frame)

            value = (res.label if args.mode == "cnn" else res.count) \
                if res.phase == "hand" else res.phase
            if value != last_reported:
                log.info("frame %d: %s", n, value)
                last_reported = value

            if args.headless:
                continue

            t_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            cv2.imshow(MAIN_WIN, render(frame, res, pipeline.threshold, show_debug,
                                        fps, args.mode))
            if show_debug:
                mask = res.mask if res.mask is not None else \
                    np.zeros((res.roi.height, res.roi.width), np.uint8)
                cv2.imshow(DEBUG_WIN, mask)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")) or window_closed(MAIN_WIN):
                break
            if k in (ord("r"), ord("R")):
                pipeline.reset()
                log.info("Background reset - re-learning.")
            elif k in (ord("+"), ord("=")):
                log.info("Threshold -> %d", pipeline.adjust_threshold(+5))
            elif k in (ord("-"), ord("_")):
                log.info("Threshold -> %d", pipeline.adjust_threshold(-5))
            elif k in (ord("d"), ord("D")):
                show_debug = not show_debug
                if not show_debug:
                    try:
                        cv2.destroyWindow(DEBUG_WIN)
                    except cv2.error:
                        pass
                log.info("Debug window -> %s", "ON" if show_debug else "OFF")
            elif show_debug and window_closed(DEBUG_WIN):
                show_debug = False  # user closed the debug window with its X
    except KeyboardInterrupt:
        log.info("Interrupted.")
    finally:
        source.release()
        if not args.headless:
            cv2.destroyAllWindows()
    log.info("Session ended after %d frames.", n)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="handsense",
                                description="Real-time finger counting & gesture recognition")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--mode", choices=("geometric", "cnn"), default="geometric",
                   help="geometric: 0-5 finger count (no model). cnn: trained classifier.")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--source", help="video file to process instead of a webcam")
    p.add_argument("--threshold", type=int, help="initial segmentation threshold (5-150)")
    p.add_argument("--bg-frames", type=int, help="frames used to learn the background")
    p.add_argument("--model", default=str(MODEL_PATH), help="CNN model (.keras)")
    p.add_argument("--labels", default=str(LABEL_MAP_PATH), help="label_map.json")
    p.add_argument("--no-debug", action="store_true", help="hide the segmentation window")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the image")
    p.add_argument("--headless", action="store_true", help="no windows; log results only")
    p.add_argument("--max-frames", type=int, help="stop after N frames")
    p.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="[%(levelname)s] %(message)s")
    if args.threshold is not None and not 5 <= args.threshold <= 150:
        log.error("--threshold must be between 5 and 150")
        return 2
    if args.bg_frames is not None and args.bg_frames < 1:
        log.error("--bg-frames must be >= 1")
        return 2
    if args.max_frames is not None and args.max_frames < 1:
        log.error("--max-frames must be >= 1")
        return 2
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
