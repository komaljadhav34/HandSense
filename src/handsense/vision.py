"""Core computer-vision pipeline: ROI handling, background model,
hand segmentation, geometric finger counting and CNN crop preparation.

Everything here is pure (no windows, no camera) so it is fully unit-testable.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import REF_FRAME_H, REF_FRAME_W, ROI, Settings


# ──────────────────────────────────────────────────────────────────────────────
# ROI
# ──────────────────────────────────────────────────────────────────────────────

def fit_roi(roi: ROI, frame_w: int, frame_h: int) -> ROI:
    """Return `roi` rescaled to the actual frame size and clamped inside it.

    The ROI is authored for a 640x480 frame. Cameras frequently ignore the
    requested resolution (e.g. deliver 320x240 or 1280x720); slicing a fixed
    ROI would then produce an empty/truncated region and crash downstream.
    """
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"Invalid frame size {frame_w}x{frame_h}")
    sx, sy = frame_w / REF_FRAME_W, frame_h / REF_FRAME_H
    left = int(round(roi.left * sx))
    right = int(round(roi.right * sx))
    top = int(round(roi.top * sy))
    bottom = int(round(roi.bottom * sy))
    left, right = max(0, min(left, frame_w - 1)), max(1, min(right, frame_w))
    top, bottom = max(0, min(top, frame_h - 1)), max(1, min(bottom, frame_h))
    if right - left < 16 or bottom - top < 16:
        raise ValueError(f"ROI {roi} does not fit a {frame_w}x{frame_h} frame")
    return ROI(top=top, bottom=bottom, left=left, right=right)


def preprocess_roi(frame: np.ndarray, roi: ROI, blur_kernel: int = 9) -> np.ndarray:
    """Crop the ROI from a BGR (or gray) frame -> blurred grayscale."""
    region = frame[roi.top:roi.bottom, roi.left:roi.right]
    if region.ndim == 3:
        if region.shape[2] == 4:
            region = cv2.cvtColor(region, cv2.COLOR_BGRA2GRAY)
        else:
            region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    k = blur_kernel | 1  # kernel must be odd
    return cv2.GaussianBlur(region, (k, k), 0)


# ──────────────────────────────────────────────────────────────────────────────
# Background model
# ──────────────────────────────────────────────────────────────────────────────

class BackgroundModel:
    """Running-average background, learned over the first `frames_needed` frames."""

    def __init__(self, frames_needed: int = 50, accum_weight: float = 0.5):
        if frames_needed < 1:
            raise ValueError("frames_needed must be >= 1")
        self.frames_needed = frames_needed
        self.accum_weight = accum_weight
        self._bg: np.ndarray | None = None
        self.frames_seen = 0

    def reset(self) -> None:
        self._bg = None
        self.frames_seen = 0

    @property
    def ready(self) -> bool:
        return self._bg is not None and self.frames_seen >= self.frames_needed

    @property
    def progress(self) -> float:
        return min(self.frames_seen / self.frames_needed, 1.0)

    def update(self, gray: np.ndarray) -> None:
        if self._bg is None or self._bg.shape != gray.shape:
            # (re)initialise - also handles a resolution change mid-stream
            self._bg = gray.astype(np.float32)
            self.frames_seen = 1
            return
        cv2.accumulateWeighted(gray, self._bg, self.accum_weight)
        self.frames_seen += 1

    def as_uint8(self) -> np.ndarray | None:
        # convertScaleAbs rounds & saturates; astype('uint8') truncated.
        return None if self._bg is None else cv2.convertScaleAbs(self._bg)


# ──────────────────────────────────────────────────────────────────────────────
# Segmentation
# ──────────────────────────────────────────────────────────────────────────────

def segment_hand(gray: np.ndarray, background: BackgroundModel, threshold: int,
                 min_area: int, morph_kernel: int = 3
                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (binary_mask, largest_contour) or None if no hand is present."""
    bg = background.as_uint8()
    if bg is None or bg.shape != gray.shape:
        return None

    diff = cv2.absdiff(bg, gray)
    _, thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None

    # Keep only the hand blob in the mask (drop secondary noise blobs).
    mask = np.zeros_like(thresh)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    return mask, largest


# ──────────────────────────────────────────────────────────────────────────────
# Geometric finger counting
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FingerResult:
    count: int
    fingertips: list[tuple[int, int]] = field(default_factory=list)
    palm_center: tuple[int, int] | None = None
    palm_radius: float = 0.0


def _palm(mask: np.ndarray) -> tuple[tuple[int, int], float]:
    """Centre/radius of the largest inscribed circle (robust palm estimate)."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    return (int(max_loc[0]), int(max_loc[1])), float(max_val)


def _merge_points(points: list[tuple[int, int]], min_dist: float) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for p in points:
        if all(math.dist(p, q) >= min_dist for q in merged):
            merged.append(p)
    return merged


def count_fingers(contour: np.ndarray | None, mask: np.ndarray | None,
                  settings: Settings) -> FingerResult:
    """Count extended fingers (0-5) from a hand contour.

    Valleys between fingers are convexity defects whose angle is acute and
    whose depth is significant relative to the hand size; N valleys -> N+1
    fingers. With no valleys, a single raised finger is distinguished from a
    fist by how far the highest point reaches beyond the palm circle.
    """
    if contour is None or len(contour) < 5:
        return FingerResult(0)

    center, radius = (None, 0.0)
    if mask is not None and mask.any():
        center, radius = _palm(mask)

    _, _, _, h = cv2.boundingRect(contour)
    min_depth = max(settings.min_defect_depth_px, settings.min_defect_depth_ratio * h)

    hull = cv2.convexHull(contour, returnPoints=False)
    defects = None
    if hull is not None and len(hull) > 3:
        # Indices must be monotonic (else cv2 raises on self-touching contours)
        # and the array C-contiguous (a reversed view makes cv2 read garbage).
        hull = np.ascontiguousarray(np.sort(hull.reshape(-1))[::-1]).reshape(-1, 1)
        try:
            defects = cv2.convexityDefects(contour, hull)
        except cv2.error:
            defects = None

    valleys = 0
    tips: list[tuple[int, int]] = []
    if defects is not None and len(defects):
        # OpenCV 4.x returns (N,1,4); OpenCV 5.x returns (N,4).
        for s, e, f, d in defects.reshape(-1, 4):
            start = tuple(int(v) for v in contour[s][0])
            end = tuple(int(v) for v in contour[e][0])
            far = tuple(int(v) for v in contour[f][0])
            depth = d / 256.0  # fixed-point -> pixels
            if depth < min_depth:
                continue
            a = math.dist(start, end)
            b = math.dist(start, far)
            c = math.dist(end, far)
            if b * c == 0:
                continue
            cos_ang = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))
            angle = math.degrees(math.acos(cos_ang))
            # valley must point "down" into the hand, i.e. below both tips
            # (rejects the wrist/forearm notch at the bottom of the ROI)
            if angle <= settings.max_defect_angle_deg and far[1] > min(start[1], end[1]):
                valleys += 1
                tips.extend([start, end])

    if valleys:
        count = valleys + 1
        tips = _merge_points(tips, max(12.0, 0.06 * h))
    else:
        # 0 or 1 finger: compare topmost reach to palm size
        pts = contour.reshape(-1, 2)
        top = tuple(int(v) for v in pts[pts[:, 1].argmin()])
        if center is not None and radius > 0:
            reach = math.dist(top, center) / radius
            count = 1 if reach >= settings.single_finger_ratio else 0
        else:
            count = 1
        tips = [top] if count else []

    count = min(count, 5)
    return FingerResult(count, tips[:count], center, radius)


class CountSmoother:
    """Rolling majority vote over the last N raw counts."""

    def __init__(self, window: int = 7):
        self.buf: collections.deque[int] = collections.deque(maxlen=max(1, window))

    def update(self, value: int) -> int:
        self.buf.append(value)
        # ties -> most recent of the tied values, so the display follows the hand
        counts = collections.Counter(self.buf)
        best = max(counts.values())
        for v in reversed(self.buf):
            if counts[v] == best:
                return v
        return value  # unreachable

    def clear(self) -> None:
        self.buf.clear()


# ──────────────────────────────────────────────────────────────────────────────
# CNN crop preparation (shared by data collection and inference)
# ──────────────────────────────────────────────────────────────────────────────

def square_crop(mask: np.ndarray, contour: np.ndarray, pad: int = 10) -> np.ndarray:
    """Bounding-box crop of the hand, padded to a square with black borders.

    Padding to square preserves the aspect ratio; resizing a non-square crop
    to 64x64 would otherwise distort hand shape differently per sample.
    """
    x, y, w, h = cv2.boundingRect(contour)
    H, W = mask.shape[:2]
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        crop = mask
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    top = (side - ch) // 2
    left = (side - cw) // 2
    return cv2.copyMakeBorder(crop, top, side - ch - top, left, side - cw - left,
                              cv2.BORDER_CONSTANT, value=0)


def to_model_input(crop: np.ndarray, img_size: int) -> np.ndarray:
    """Binary crop -> (1, img_size, img_size, 1) float32 in [0, 1]."""
    img = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0)[None, :, :, None]
