"""
Dataset collection tool for the CNN mode  (command: ``handsense-collect``).

Captures binary hand-mask crops from the webcam using EXACTLY the same
segmentation + square-crop pipeline as live inference, so there is no
train/inference domain gap.

Output layout (one folder per class, numeric names):
    data/dataset/train/<gesture>/<n>.png
    data/dataset/test/<gesture>/<n>.png

Keys:
    SPACE   start / pause capturing for the current gesture
    + / =   next gesture        -  previous gesture
    s       toggle train / test split
    r       reset background (recalibrate)
    q / Esc quit

Existing images are never overwritten: numbering continues after the highest
file already present, so you can stop and resume at any time.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .app import DARK, GREEN, ORANGE, WHITE, YELLOW, draw_text, render, window_closed
from .camera import SourceError, VideoSource
from .config import DATASET_ROOT, GESTURE_NAMES, Settings
from .pipeline import HandPipeline
from .vision import square_crop

log = logging.getLogger("handsense.collect")
WIN = "HandSense - Data Collection"
PREVIEW_WIN = "HandSense - What the model sees"
_NUM_RE = re.compile(r"^(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)


def next_index(folder: Path) -> int:
    """First unused numeric file index in `folder` (0 if empty/missing)."""
    if not folder.is_dir():
        return 0
    nums = [int(m.group(1)) for p in folder.iterdir() if (m := _NUM_RE.match(p.name))]
    return max(nums) + 1 if nums else 0


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if _NUM_RE.match(p.name))


def parse_classes(spec: str) -> list[int]:
    """'1-10' -> [1..10];  '0,1,2,5' -> [0,1,2,5]."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if a > b:
                raise ValueError(f"Bad range {part!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 0:
        raise ValueError(f"Invalid class spec {spec!r}")
    return sorted(out)


def save_crop(folder: Path, crop: np.ndarray, index: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index}.png"       # PNG: lossless - JPEG blurs binary masks
    if not cv2.imwrite(str(path), crop):
        raise OSError(f"Failed to write {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect gesture images for CNN training")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", help="video file instead of a webcam")
    ap.add_argument("--autostart", action="store_true", help="start capturing immediately")
    ap.add_argument("--headless", action="store_true", help="no windows (implies --autostart)")
    ap.add_argument("--max-frames", type=int, help="stop after N frames")
    ap.add_argument("--images", type=int, default=300, help="target images per class/split")
    ap.add_argument("--classes", default="1-10", help="e.g. '1-10' or '0-5'")
    ap.add_argument("--out", default=str(DATASET_ROOT), help="dataset root folder")
    ap.add_argument("--interval", type=float, default=0.05,
                    help="min seconds between saved frames (reduces duplicates)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    try:
        classes = parse_classes(args.classes)
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    if args.images < 1:
        log.error("--images must be >= 1")
        return 2

    root = Path(args.out)
    settings = Settings()
    pipeline = HandPipeline(settings)
    try:
        source = VideoSource(args.source if args.source else args.camera)
    except SourceError as exc:
        log.error("%s", exc)
        return 1

    ci, split, last_save, n = 0, "train", 0.0, 0
    capturing = args.autostart or args.headless
    interval = 0.0 if args.source else args.interval   # files: every frame counts

    def folder() -> Path:
        return root / split / str(classes[ci])

    def announce():
        log.info("Split=%s  gesture=%d (%s)  have %d/%d", split, classes[ci],
                 GESTURE_NAMES.get(classes[ci], classes[ci]),
                 count_images(folder()), args.images)

    log.info("Dataset root: %s", root.resolve())
    announce()
    log.info("Keys: SPACE=start/pause  +/-=gesture  s=split  r=reset  q=quit")

    try:
        while args.max_frames is None or n < args.max_frames:
            try:
                frame = source.read()
            except SourceError as exc:
                log.error("%s", exc)
                return 1
            if frame is None:
                break
            n += 1
            frame = cv2.flip(frame, 1)
            res = pipeline.process(frame)
            have = count_images(folder())
            done = have >= args.images

            if res.phase == "hand":
                crop = square_crop(res.mask, res.contour, settings.crop_pad)
                if not args.headless:
                    cv2.imshow(PREVIEW_WIN, cv2.resize(crop, (200, 200),
                                                       interpolation=cv2.INTER_NEAREST))
                now = time.monotonic()
                if capturing and not done and now - last_save >= interval:
                    save_crop(folder(), crop, next_index(folder()))
                    last_save = now
                    have += 1
                    if have >= args.images:
                        capturing = args.headless and ci < len(classes) - 1
                        log.info("Gesture %d complete (%d images). Press + for next.",
                                 classes[ci], have)

            if args.headless:
                continue
            out = render(frame, res, pipeline.threshold, False, 0.0, "collect")
            g = classes[ci]
            status = (f"[{split.upper()}] {GESTURE_NAMES.get(g, g)} ({g})  {have}/{args.images}  "
                      + ("DONE - press +" if done else
                         "CAPTURING" if capturing else "PAUSED - SPACE to capture"))
            colour = GREEN if done else (YELLOW if capturing else ORANGE)
            draw_text(out, status, (10, 45), 0.6, colour, 2)
            bar_w = out.shape[1] - 20
            cv2.rectangle(out, (10, 52), (10 + bar_w, 60), DARK, -1)
            cv2.rectangle(out, (10, 52), (10 + int(bar_w * min(have / args.images, 1)), 60),
                          GREEN, -1)
            cv2.rectangle(out, (10, 52), (10 + bar_w, 60), WHITE, 1)
            cv2.imshow(WIN, out)

            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")) or window_closed(WIN):
                break
            if k == ord(" "):
                if res.phase == "calibrating":
                    log.info("Wait for calibration to finish.")
                elif done:
                    log.info("Gesture already complete - press + for next.")
                else:
                    capturing = not capturing
                    log.info("Capturing %s", "ON" if capturing else "paused")
            elif k in (ord("+"), ord("=")) and ci < len(classes) - 1:
                ci, capturing = ci + 1, False
                announce()
            elif k in (ord("-"), ord("_")) and ci > 0:
                ci, capturing = ci - 1, False
                announce()
            elif k in (ord("s"), ord("S")):
                split, capturing = ("test" if split == "train" else "train"), False
                announce()
            elif k in (ord("r"), ord("R")):
                pipeline.reset()
                capturing = False
                log.info("Background reset.")
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        if not args.headless:
            cv2.destroyAllWindows()

    log.info("Finished. Dataset: %s", root.resolve())
    log.info("Next: handsense-train --data \"%s\"", root.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
