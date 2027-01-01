"""End-to-end tests of the CLI / live loop using generated video files."""
import logging
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from handsense import app, camera
from handsense.camera import SourceError, VideoSource
from synthetic import video_sequence

ROOT = Path(__file__).resolve().parent.parent


def _env():
    """Subprocess env that finds the package even without `pip install -e .`."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    return env


def write_video(path: Path, frames) -> Path:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    assert vw.isOpened()
    for f in frames:
        vw.write(f)
    vw.release()
    return path


@pytest.fixture(scope="module")
def demo_video(tmp_path_factory):
    frames = video_sequence([2, 5, -1, 0, 3], bg_frames=50, frames_per_segment=20)
    return write_video(tmp_path_factory.mktemp("vid") / "demo.avi", frames)


def test_headless_run_reports_counts(demo_video, caplog):
    caplog.set_level(logging.INFO, logger="handsense")
    rc = app.main(["--source", str(demo_video), "--headless"])
    assert rc == 0
    reported = [r.getMessage().split(": ", 1)[1] for r in caplog.records
                if r.getMessage().startswith("frame ")]
    # collapse to the stable values seen, in order
    stable = [v for i, v in enumerate(reported) if i == 0 or v != reported[i - 1]]
    for expected in ("calibrating", "2", "5", "no_hand", "0", "3"):
        assert expected in stable, (expected, stable)
    assert stable.index("2") < stable.index("5") < stable.index("0") < stable.index("3")
    assert "End of video stream." in caplog.text


def test_max_frames_limits_run(demo_video, caplog):
    caplog.set_level(logging.INFO, logger="handsense")
    assert app.main(["--source", str(demo_video), "--headless", "--max-frames", "10"]) == 0
    assert "after 10 frames" in caplog.text


def test_missing_source_exit_code(tmp_path):
    assert app.main(["--source", str(tmp_path / "nope.avi"), "--headless"]) == 1


@pytest.mark.parametrize("argv", [["--threshold", "999"], ["--bg-frames", "0"],
                                  ["--max-frames", "0"]])
def test_invalid_args_exit_code(argv):
    assert app.main(argv + ["--headless"]) == 2


def test_cnn_mode_without_model_fails_cleanly(tmp_path, demo_video):
    rc = app.main(["--mode", "cnn", "--model", str(tmp_path / "m.keras"),
                   "--source", str(demo_video), "--headless"])
    assert rc == 2


def test_render_all_phases_ascii_safe(demo_video):
    from handsense.pipeline import HandPipeline
    p = HandPipeline()
    cap = cv2.VideoCapture(str(demo_video))
    phases = set()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        r = p.process(f)
        out = app.render(f, r, p.threshold, True, 30.0, "geometric")
        assert out.shape == f.shape
        phases.add(r.phase)
    cap.release()
    assert phases == {"calibrating", "hand", "no_hand"}


def test_module_entry_help_runs():
    out = subprocess.run([sys.executable, "-m", "handsense", "--help"], env=_env(),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "--mode" in out.stdout


def test_module_entry_headless_video(demo_video):
    out = subprocess.run([sys.executable, "-m", "handsense",
                          "--source", str(demo_video), "--headless"], env=_env(),
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "frame" in out.stderr and "Session ended" in out.stderr


# ── camera robustness ─────────────────────────────────────────────────────────

class _DeadCap:
    def __init__(self, *a, **k):
        self.opened = True

    def isOpened(self):
        return self.opened

    def set(self, *a):
        return True

    def read(self):
        return False, None

    def release(self):
        pass


def test_dead_camera_raises_instead_of_spinning(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", _DeadCap)
    monkeypatch.setattr(camera.time, "sleep", lambda *_: None)
    src = VideoSource(0, max_failures=3, reconnect_attempts=2)
    with pytest.raises(SourceError):
        src.read()


def test_camera_recovers_after_transient_failures(monkeypatch):
    frame = np.zeros((480, 640, 3), np.uint8)
    seq = iter([(False, None)] * 5 + [(True, frame)])

    class FlakyCap(_DeadCap):
        def read(self):
            return next(seq)

    monkeypatch.setattr(camera.cv2, "VideoCapture", FlakyCap)
    monkeypatch.setattr(camera.time, "sleep", lambda *_: None)
    assert VideoSource(0, max_failures=30).read() is frame


def test_unopenable_camera_raises(monkeypatch):
    class Closed(_DeadCap):
        def isOpened(self):
            return False
    monkeypatch.setattr(camera.cv2, "VideoCapture", Closed)
    with pytest.raises(SourceError):
        VideoSource(3)


def test_dead_camera_app_exit_code(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", _DeadCap)
    monkeypatch.setattr(camera.time, "sleep", lambda *_: None)
    assert app.main(["--headless"]) == 1
