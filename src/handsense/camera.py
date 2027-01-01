"""Resilient video source: webcam index or video file, with reconnects."""
from __future__ import annotations

import logging
import platform
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


class SourceError(RuntimeError):
    pass


class VideoSource:
    def __init__(self, source: int | str = 0, width: int = 640, height: int = 480,
                 max_failures: int = 30, reconnect_attempts: int = 3):
        self.source = source
        self.is_file = isinstance(source, str)
        self.width, self.height = width, height
        self.max_failures = max_failures
        self.reconnect_attempts = reconnect_attempts
        self.cap: cv2.VideoCapture | None = None
        self._open()

    def _open(self) -> None:
        if self.cap is not None:
            self.cap.release()
        if self.is_file:
            self.cap = cv2.VideoCapture(self.source)
        else:
            # DirectShow opens much faster than MSMF on Windows.
            backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(self.source), backend)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(self.source))
        if not self.cap.isOpened():
            raise SourceError(
                f"Cannot open video source {self.source!r}. "
                + ("Check the file path." if self.is_file else
                   "Is a webcam connected and not used by another app? "
                   "Try a different --camera index."))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        log.info("Opened video source %r", self.source)

    def read(self) -> np.ndarray | None:
        """Next frame, or None at end of stream. Raises SourceError if a camera dies."""
        failures = 0
        attempts = 0
        while True:
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                return frame
            if self.is_file:
                return None  # end of file
            failures += 1
            if failures < self.max_failures:
                time.sleep(0.01)
                continue
            if attempts >= self.reconnect_attempts:
                raise SourceError(f"Camera {self.source} stopped delivering frames.")
            attempts += 1
            failures = 0
            log.warning("Camera read failing; reconnecting (%d/%d)...",
                        attempts, self.reconnect_attempts)
            time.sleep(0.5)
            try:
                self._open()
            except SourceError:
                pass

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
