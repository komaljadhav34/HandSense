"""Synthetic hand-image generator used by the test-suite.

Draws a palm plus N extended fingers (and a folded thumb/fist when N == 0)
onto a noisy static background so the full segmentation -> counting
pipeline can be exercised deterministically without a webcam.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

FRAME_W, FRAME_H = 640, 480


def background_frame(seed: int = 0, w: int = FRAME_W, h: int = FRAME_H) -> np.ndarray:
    """A static, mildly textured BGR background."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 60, np.uint8)
    # gentle gradient + texture so it is not trivially flat
    grad = np.linspace(0, 40, w, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 3, (h, w, 3)).astype(np.float32)
    return np.clip(base + grad + noise, 0, 255).astype(np.uint8)


def sensor_noise(frame: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 2, frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def draw_hand(frame: np.ndarray, fingers: int, cx: int = 300, cy: int = 330,
              scale: float = 1.0, tilt_deg: float = 0.0,
              colour=(170, 190, 225)) -> np.ndarray:
    """Draw a hand with `fingers` (0-5) extended fingers, palm centred at (cx, cy).

    Coordinates are full-frame. The default position sits inside the default
    ROI (x 150-450, y 100-400). The wrist/forearm extends down to the ROI
    bottom edge like a real arm would.
    """
    out = frame.copy()
    s = scale
    palm_w, palm_h = int(70 * s), int(60 * s)
    cv2.ellipse(out, (cx, cy), (palm_w, palm_h), tilt_deg, 0, 360, colour, -1)
    # forearm down to the bottom of the image
    cv2.rectangle(out, (cx - int(50 * s), cy), (cx + int(50 * s), FRAME_H), colour, -1)

    if fingers == 0:
        # fist: knuckle bump only
        cv2.ellipse(out, (cx, cy - int(45 * s)), (int(65 * s), int(30 * s)),
                    tilt_deg, 0, 360, colour, -1)
        return out

    # spread fingers evenly over a fan; thumb is the 5th, at a wide angle
    length = int(95 * s)
    width = int(20 * s)
    if fingers <= 4:
        span = 18 * (fingers - 1)
        angles = [(-span / 2 + 18 * i) for i in range(fingers)]
    else:
        angles = [-27, -9, 9, 27, -75]          # four fingers + thumb
    for i, a in enumerate(angles):
        ang = math.radians(a + tilt_deg)
        is_thumb = fingers == 5 and i == 4
        L = int(length * (0.75 if is_thumb else 1.0))
        base = (cx + int(math.sin(ang) * palm_w * 0.55),
                cy - int(math.cos(ang) * palm_h * 0.75))
        tip = (base[0] + int(math.sin(ang) * L), base[1] - int(math.cos(ang) * L))
        cv2.line(out, base, tip, colour, width, cv2.LINE_AA)
        cv2.circle(out, tip, width // 2, colour, -1, cv2.LINE_AA)
    return out


def video_sequence(fingers_per_segment: list[int], bg_frames: int = 60,
                   frames_per_segment: int = 20, seed: int = 0) -> list[np.ndarray]:
    """Background-only frames followed by hand segments.

    Frames are produced *un-mirrored*: the app flips frames horizontally,
    which is symmetric for our centred synthetic hands anyway.
    """
    bg = background_frame(seed)
    frames = [sensor_noise(bg, i) for i in range(bg_frames)]
    k = bg_frames
    for n in fingers_per_segment:
        for _ in range(frames_per_segment):
            if n < 0:
                frames.append(sensor_noise(bg, k))
            else:
                frames.append(sensor_noise(draw_hand(bg, n), k))
            k += 1
    return frames
