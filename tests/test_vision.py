import cv2
import numpy as np
import pytest

from handsense import vision
from handsense.config import ROI, Settings
from handsense.vision import (BackgroundModel, CountSmoother, count_fingers, fit_roi,
                              preprocess_roi, segment_hand, square_crop, to_model_input)
from synthetic import background_frame, draw_hand, sensor_noise

S = Settings()


def _learned_bg(bg, roi=S.roi):
    model = BackgroundModel(S.bg_frames)
    for i in range(S.bg_frames):
        model.update(preprocess_roi(sensor_noise(bg, i), roi))
    return model


# ── ROI ───────────────────────────────────────────────────────────────────────

def test_fit_roi_identity_at_reference_size():
    assert fit_roi(ROI(), 640, 480) == ROI()


@pytest.mark.parametrize("w,h", [(320, 240), (1280, 720), (1920, 1080), (352, 288)])
def test_fit_roi_scales_inside_frame(w, h):
    r = fit_roi(ROI(), w, h)
    assert 0 <= r.left < r.right <= w and 0 <= r.top < r.bottom <= h
    frame = np.zeros((h, w, 3), np.uint8)
    assert preprocess_roi(frame, r).shape == (r.height, r.width)


def test_fit_roi_rejects_tiny_frames():
    with pytest.raises(ValueError):
        fit_roi(ROI(), 10, 10)
    with pytest.raises(ValueError):
        fit_roi(ROI(), 0, 480)


def test_preprocess_accepts_gray_and_bgra():
    r = ROI()
    for frame in (np.zeros((480, 640), np.uint8), np.zeros((480, 640, 4), np.uint8)):
        assert preprocess_roi(frame, r).shape == (300, 300)


# ── Background ────────────────────────────────────────────────────────────────

def test_background_progress_and_ready():
    m = BackgroundModel(3)
    g = np.zeros((10, 10), np.uint8)
    assert not m.ready and m.as_uint8() is None
    for _ in range(3):
        m.update(g)
    assert m.ready and m.progress == 1.0


def test_background_reinitialises_on_shape_change():
    m = BackgroundModel(2)
    m.update(np.zeros((10, 10), np.uint8)); m.update(np.zeros((10, 10), np.uint8))
    m.update(np.zeros((20, 20), np.uint8))
    assert m.as_uint8().shape == (20, 20) and not m.ready


def test_background_rounds_instead_of_truncating():
    m = BackgroundModel(2, accum_weight=0.5)
    m.update(np.full((4, 4), 100, np.uint8))
    m.update(np.full((4, 4), 101, np.uint8))     # -> 100.5
    assert m.as_uint8()[0, 0] in (100, 101)
    m2 = BackgroundModel(1); m2.update(np.full((2, 2), 200, np.uint8))
    m2._bg[:] = 199.9
    assert m2.as_uint8()[0, 0] == 200             # astype would give 199


def test_background_rejects_zero_frames():
    with pytest.raises(ValueError):
        BackgroundModel(0)


# ── Segmentation ──────────────────────────────────────────────────────────────

def test_segment_empty_scene_is_none():
    bg = background_frame()
    model = _learned_bg(bg)
    assert segment_hand(preprocess_roi(sensor_noise(bg, 999), S.roi), model,
                        S.seg_threshold, S.min_contour_area) is None


def test_segment_without_background_is_none():
    assert segment_hand(np.zeros((300, 300), np.uint8), BackgroundModel(), 25, 100) is None


def test_segment_mask_contains_only_largest_blob():
    bg = background_frame()
    model = _learned_bg(bg)
    frame = draw_hand(bg, 2)
    cv2.circle(frame, (170, 120), 12, (255, 255, 255), -1)  # small noise blob in ROI
    mask, contour = segment_hand(preprocess_roi(frame, S.roi), model,
                                 S.seg_threshold, S.min_contour_area)
    assert mask[20, 20] == 0 and cv2.contourArea(contour) > S.min_contour_area


# ── Counting ──────────────────────────────────────────────────────────────────

def _count(frame, model):
    mask, contour = segment_hand(preprocess_roi(frame, S.roi), model,
                                 S.seg_threshold, S.min_contour_area)
    return count_fingers(contour, mask, S)


@pytest.mark.parametrize("n", range(6))
@pytest.mark.parametrize("scale,tilt,dx", [(1.0, 0, 0), (0.8, 10, -30),
                                           (1.1, -12, 20), (0.9, 0, 40)])
def test_count_fingers_synthetic(n, scale, tilt, dx):
    bg = background_frame()
    model = _learned_bg(bg)
    res = _count(draw_hand(bg, n, cx=300 + dx, scale=scale, tilt_deg=tilt), model)
    assert res.count == n
    assert len(res.fingertips) == n          # one marker per finger (was n-1)


def test_fist_is_zero_not_one():
    bg = background_frame()
    assert _count(draw_hand(bg, 0), _learned_bg(bg)).count == 0


@pytest.mark.parametrize("shape", ["opencv4", "opencv5"])
def test_count_handles_both_defect_layouts(monkeypatch, shape):
    """OpenCV 4 returns defects as (N,1,4); OpenCV 5 as (N,4). Both must work."""
    real = cv2.convexityDefects

    def fake(c, h):
        d = real(c, h)
        if d is None:
            return d
        return d.reshape(-1, 1, 4) if shape == "opencv4" else d.reshape(-1, 4)

    monkeypatch.setattr(vision.cv2, "convexityDefects", fake)
    bg = background_frame()
    assert _count(draw_hand(bg, 3), _learned_bg(bg)).count == 3


def test_count_degenerate_inputs():
    assert count_fingers(None, None, S).count == 0
    tiny = np.array([[[0, 0]], [[1, 0]], [[1, 1]]], np.int32)
    assert count_fingers(tiny, None, S).count == 0
    # a plain square (no mask) must not crash
    sq = np.array([[[0, 0]], [[100, 0]], [[100, 100]], [[50, 100]], [[0, 100]]], np.int32)
    assert 0 <= count_fingers(sq, None, S).count <= 5


def test_count_survives_cv2_error(monkeypatch):
    def boom(*_):
        raise cv2.error("non-monotonous")
    monkeypatch.setattr(vision.cv2, "convexityDefects", boom)
    bg = background_frame()
    res = _count(draw_hand(bg, 3), _learned_bg(bg))
    assert res.count in (0, 1)


# ── Smoothing ─────────────────────────────────────────────────────────────────

def test_smoother_majority_and_tie_follows_latest():
    s = CountSmoother(5)
    for v in (2, 2, 2, 3):
        out = s.update(v)
    assert out == 2
    s.update(3)                               # 2,2,2,3,3 -> 2
    assert s.update(3) == 3                   # 2,2,3,3,3 -> 3
    s2 = CountSmoother(4)
    for v in (1, 1, 4):
        s2.update(v)
    assert s2.update(4) == 4                  # tie 1/4 -> most recent wins
    s2.clear()
    assert s2.update(5) == 5


# ── CNN crop ──────────────────────────────────────────────────────────────────

def test_square_crop_is_square_and_keeps_aspect():
    mask = np.zeros((300, 300), np.uint8)
    cv2.rectangle(mask, (100, 50), (140, 250), 255, -1)   # tall 41x201
    c, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop = square_crop(mask, c[0], pad=10)
    assert crop.shape[0] == crop.shape[1] == 221
    ys, xs = np.nonzero(crop)
    assert (ys.max() - ys.min()) / (xs.max() - xs.min()) == pytest.approx(200 / 40, rel=0.05)


def test_square_crop_at_border():
    mask = np.zeros((100, 100), np.uint8)
    cv2.rectangle(mask, (0, 0), (30, 99), 255, -1)
    c, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop = square_crop(mask, c[0], pad=10)
    assert crop.shape[0] == crop.shape[1]


def test_to_model_input_shape_range():
    x = to_model_input(np.full((120, 120), 255, np.uint8), 64)
    assert x.shape == (1, 64, 64, 1) and x.dtype == np.float32
    assert x.min() >= 0 and x.max() == pytest.approx(1.0)
