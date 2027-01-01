"""Stateful per-frame processing shared by the live app and tests."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .config import ROI, Settings
from .vision import (BackgroundModel, CountSmoother, FingerResult, count_fingers,
                     fit_roi, preprocess_roi, segment_hand, square_crop)


@dataclass
class FrameResult:
    phase: str                          # "calibrating" | "no_hand" | "hand"
    roi: ROI
    progress: float = 1.0
    mask: np.ndarray | None = None
    contour: np.ndarray | None = None   # ROI coordinates
    raw: FingerResult | None = None
    count: int | None = None            # smoothed geometric count
    label: str | None = None            # CNN label (cnn mode)
    confidence: float | None = None


class HandPipeline:
    """Background learning -> segmentation -> counting (+ optional CNN)."""

    def __init__(self, settings: Settings | None = None,
                 classifier: Callable[[np.ndarray], tuple[str, float]] | None = None):
        self.s = settings or Settings()
        self.threshold = self.s.seg_threshold
        self.background = BackgroundModel(self.s.bg_frames, self.s.accum_weight)
        self.smoother = CountSmoother(self.s.smoothing_window)
        self.classifier = classifier
        self._frame_size: tuple[int, int] | None = None
        self.roi: ROI | None = None
        self._scaled = self.s          # pixel thresholds adapted to the fitted ROI

    # ── controls ──────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.background.reset()
        self.smoother.clear()

    def adjust_threshold(self, delta: int) -> int:
        self.threshold = int(np.clip(self.threshold + delta,
                                     self.s.seg_threshold_min, self.s.seg_threshold_max))
        return self.threshold

    # ── processing ────────────────────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> FrameResult:
        if frame is None or frame.ndim < 2 or frame.size == 0:
            raise ValueError("Empty frame")
        h, w = frame.shape[:2]
        if self._frame_size != (w, h):
            # first frame or resolution change -> refit ROI and re-learn
            self._frame_size = (w, h)
            self.roi = fit_roi(self.s.roi, w, h)
            # Pixel-based thresholds are authored for the 300x300 reference ROI;
            # scale them so low/high-resolution cameras behave the same.
            k = self.roi.width / self.s.roi.width
            self._scaled = replace(self.s,
                                   min_contour_area=max(1, int(self.s.min_contour_area * k * k)),
                                   min_defect_depth_px=self.s.min_defect_depth_px * k)
            self.reset()
        roi = self.roi
        gray = preprocess_roi(frame, roi, self.s.blur_kernel)

        if not self.background.ready:
            self.background.update(gray)
            return FrameResult("calibrating", roi, progress=self.background.progress)

        seg = segment_hand(gray, self.background, self.threshold,
                           self._scaled.min_contour_area, self.s.morph_kernel)
        if seg is None:
            self.smoother.clear()
            return FrameResult("no_hand", roi)

        mask, contour = seg
        raw = count_fingers(contour, mask, self._scaled)
        res = FrameResult("hand", roi, mask=mask, contour=contour, raw=raw,
                          count=self.smoother.update(raw.count))
        if self.classifier is not None:
            res.label, res.confidence = self.classifier(
                square_crop(mask, contour, self.s.crop_pad))
        return res
