import cv2
import numpy as np
import pytest

from handsense.config import Settings
from handsense.pipeline import HandPipeline
from synthetic import background_frame, draw_hand, sensor_noise, video_sequence


def _run(frames, pipeline=None):
    p = pipeline or HandPipeline()
    return p, [p.process(cv2.flip(f, 1)) for f in frames]


def test_full_sequence_counts_and_phases():
    seq = [3, 5, -1, 0, 1, 2, 4]
    frames = video_sequence(seq, bg_frames=50, frames_per_segment=15)
    p, results = _run(frames)
    assert all(r.phase == "calibrating" for r in results[:50])
    for i, n in enumerate(seq):
        seg = results[50 + i * 15: 50 + (i + 1) * 15]
        tail = seg[-5:]                             # after smoothing settles
        if n < 0:
            assert all(r.phase == "no_hand" for r in seg)
        else:
            assert all(r.phase == "hand" and r.count == n for r in tail), (n, [r.count for r in tail])


def test_calibration_progress_monotonic():
    p = HandPipeline()
    bg = background_frame()
    prog = [p.process(sensor_noise(bg, i)).progress for i in range(p.s.bg_frames)]
    assert prog == sorted(prog) and prog[-1] == 1.0
    assert p.process(bg).phase == "no_hand"


def test_reset_restarts_calibration():
    p, _ = _run(video_sequence([], bg_frames=60))
    p.reset()
    assert p.process(background_frame()).phase == "calibrating"


def test_resolution_change_refits_roi_and_recalibrates():
    p, _ = _run(video_sequence([], bg_frames=60))
    big = cv2.resize(background_frame(), (1280, 720))
    r = p.process(big)
    assert r.phase == "calibrating" and r.roi.right > 450


@pytest.mark.parametrize("w,h", [(320, 240), (1280, 720)])
def test_counts_at_other_resolutions(w, h):
    s = Settings()
    s.min_contour_area = int(s.min_contour_area * (w / 640) * (h / 480))
    s.min_defect_depth_px *= w / 640
    p = HandPipeline(s)
    bg = background_frame()
    for i in range(s.bg_frames):
        p.process(cv2.resize(sensor_noise(bg, i), (w, h)))
    r = p.process(cv2.resize(draw_hand(bg, 4), (w, h)))
    assert r.phase == "hand" and r.raw.count == 4


def test_threshold_clamped():
    p = HandPipeline()
    for _ in range(100):
        p.adjust_threshold(+5)
    assert p.threshold == p.s.seg_threshold_max
    for _ in range(100):
        p.adjust_threshold(-5)
    assert p.threshold == p.s.seg_threshold_min


def test_empty_frame_rejected():
    with pytest.raises(ValueError):
        HandPipeline().process(np.zeros((0, 0, 3), np.uint8))


def test_classifier_receives_square_crop():
    seen = []

    def clf(crop):
        seen.append(crop.shape)
        return "Three", 0.9

    p = HandPipeline(classifier=clf)
    bg = background_frame()
    for i in range(p.s.bg_frames):
        p.process(sensor_noise(bg, i))
    r = p.process(draw_hand(bg, 3))
    assert r.label == "Three" and r.confidence == 0.9
    assert seen and seen[0][0] == seen[0][1]
