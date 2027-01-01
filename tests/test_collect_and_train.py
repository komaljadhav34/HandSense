"""Dataset tool helpers + an end-to-end collect -> train -> infer loop."""
import json

import cv2
import numpy as np
import pytest

from handsense import collect as cg
from handsense import train as tr
from handsense.config import Settings
from handsense.pipeline import HandPipeline
from handsense.vision import square_crop
from synthetic import background_frame, draw_hand, sensor_noise


# ── collection helpers ────────────────────────────────────────────────────────

def test_next_index_never_overwrites(tmp_path):
    d = tmp_path / "train" / "3"
    assert cg.next_index(d) == 0
    img = np.zeros((10, 10), np.uint8)
    for i in (0, 1, 7):
        cg.save_crop(d, img, i)
    (d / "notes.txt").write_text("x")
    assert cg.next_index(d) == 8 and cg.count_images(d) == 3


@pytest.mark.parametrize("spec,expected", [("1-10", list(range(1, 11))), ("0-5", list(range(6))),
                                           ("5,1,1,3", [1, 3, 5]), ("0", [0])])
def test_parse_classes(spec, expected):
    assert cg.parse_classes(spec) == expected


@pytest.mark.parametrize("spec", ["", "5-1", "-3", "a"])
def test_parse_classes_invalid(spec):
    with pytest.raises(ValueError):
        cg.parse_classes(spec)


def test_save_crop_is_lossless(tmp_path):
    img = (np.random.default_rng(0).random((32, 32)) > 0.5).astype(np.uint8) * 255
    p = cg.save_crop(tmp_path, img, 0)
    back = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    assert back is not None and np.array_equal(back, img)


# ── training helpers ──────────────────────────────────────────────────────────

def test_sort_class_names_numeric():
    assert tr.sort_class_names(["1", "10", "2", "9", "b", "a"]) == \
        ["1", "2", "9", "10", "a", "b"]


def _touch(folder, n=2):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        cv2.imwrite(str(folder / f"{i}.png"), np.zeros((8, 8), np.uint8))


def test_find_splits_variants(tmp_path):
    a = tmp_path / "a"
    _touch(a / "train" / "1"); _touch(a / "train" / "2"); _touch(a / "test" / "1")
    assert tr.find_splits(a) == (a / "train", a / "test")
    b = tmp_path / "b" / "nested"
    _touch(b / "1"); _touch(b / "2")
    assert tr.find_splits(tmp_path / "b") == (b, None)
    with pytest.raises(FileNotFoundError):
        tr.find_splits(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        tr.find_splits(tmp_path / "empty")


# ── end-to-end ────────────────────────────────────────────────────────────────

def _synthetic_dataset(root, classes=(0, 2, 5), per_class=60):
    """Use the real live pipeline to generate crops, exactly as collection does."""
    rng = np.random.default_rng(1)
    bg = background_frame()
    s = Settings()
    for split, n_img in (("train", per_class), ("test", per_class // 3)):
        for c in classes:
            p = HandPipeline(s)
            for i in range(s.bg_frames):
                p.process(sensor_noise(bg, i))
            for i in range(n_img):
                f = draw_hand(bg, c, cx=int(300 + rng.integers(-40, 40)),
                              cy=int(330 + rng.integers(-20, 20)),
                              scale=float(rng.uniform(0.85, 1.1)),
                              tilt_deg=float(rng.uniform(-12, 12)))
                r = p.process(sensor_noise(f, i))
                assert r.phase == "hand" and r.mask is not None and r.contour is not None
                cg.save_crop(root / split / str(c), square_crop(r.mask, r.contour), i)


@pytest.mark.slow
def test_train_then_live_cnn_inference(tmp_path):
    pytest.importorskip("tensorflow")
    from handsense.cnn import GestureClassifier

    data, out = tmp_path / "ds", tmp_path / "models"
    _synthetic_dataset(data)
    # pre-existing model must survive until the new one is ready
    out.mkdir(); (out / "gesture_cnn.keras").write_text("old")

    result = tr.train(data, out, epochs=12, batch=16)
    assert result["classes"] == ["0", "2", "5"]
    assert result["accuracy"] >= 0.9, result
    lm = json.loads((out / "label_map.json").read_text())
    assert lm["labels"] == {"0": "Zero", "1": "Two", "2": "Five"} and lm["img_size"] == 64
    assert (out / "training_history.png").stat().st_size > 0
    assert not [p for p in out.iterdir() if p.is_dir()]          # temp dir cleaned

    clf = GestureClassifier(out / "gesture_cnn.keras", out / "label_map.json")
    p = HandPipeline(classifier=clf)
    bg = background_frame(seed=5)
    for i in range(p.s.bg_frames):
        p.process(sensor_noise(bg, i))
    for n, name in ((0, "Zero"), (2, "Two"), (5, "Five")):
        r = p.process(draw_hand(bg, n))
        assert r.label == name, (n, r.label, r.confidence)


def test_train_failure_keeps_old_model(tmp_path):
    pytest.importorskip("tensorflow")
    out = tmp_path / "models"; out.mkdir()
    (out / "gesture_cnn.keras").write_text("old")
    with pytest.raises(FileNotFoundError):
        tr.train(tmp_path / "nope", out, epochs=1)
    assert (out / "gesture_cnn.keras").read_text() == "old"


def test_classifier_validates_label_map(tmp_path):
    from handsense.cnn import ModelNotAvailable, load_label_map
    bad = tmp_path / "lm.json"
    bad.write_text("{}")
    with pytest.raises(ModelNotAvailable):
        load_label_map(bad)
    with pytest.raises(ModelNotAvailable):
        load_label_map(tmp_path / "missing.json")


def test_collector_end_to_end_resumes_without_overwrite(tmp_path):
    from synthetic import video_sequence
    from test_app import write_video
    vid = write_video(tmp_path / "v.avi", video_sequence([3], bg_frames=50, frames_per_segment=40))
    out = tmp_path / "ds"
    args = ["--source", str(vid), "--headless", "--classes", "3", "--out", str(out)]
    assert cg.main(args + ["--images", "10"]) == 0
    folder = out / "train" / "3"
    assert cg.count_images(folder) == 10
    first = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert cg.main(args + ["--images", "25"]) == 0              # resume: +15
    assert cg.count_images(folder) == 25
    assert all((folder / n).read_bytes() == b for n, b in first.items())
    img = cv2.imread(str(folder / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape[0] == img.shape[1]      # square crop
    assert set(np.unique(img)) <= {0, 255}                       # lossless binary


def test_collector_bad_args():
    assert cg.main(["--classes", "9-1", "--headless"]) == 2
    assert cg.main(["--images", "0", "--headless"]) == 2
