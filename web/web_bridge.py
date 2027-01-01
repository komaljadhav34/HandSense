"""Browser bridge: runs the real `handsense` pipeline inside Pyodide (WebAssembly).

The web worker passes raw RGBA camera frames in; JSON results come back out.
No frame ever leaves the user's device.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from handsense import __version__
from handsense.pipeline import HandPipeline

_pipeline = HandPipeline()
_mask: np.ndarray | None = None


def process(data, width: int, height: int) -> str:
    """data: JS Uint8Array/Uint8ClampedArray of RGBA pixels (already mirrored)."""
    global _mask
    rgba = np.frombuffer(data.to_py(), np.uint8).reshape(height, width, 4)
    frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    r = _pipeline.process(frame)
    _mask = r.mask
    roi = r.roi
    out = {
        "phase": r.phase,
        "progress": round(r.progress, 3),
        "threshold": _pipeline.threshold,
        "roi": [roi.left, roi.top, roi.right, roi.bottom],
    }
    if r.phase == "hand":
        off = np.array([roi.left, roi.top])
        out["count"] = int(r.count)
        out["raw"] = int(r.raw.count)
        out["contour"] = (r.contour.reshape(-1, 2) + off).tolist()
        out["tips"] = [[int(x) + roi.left, int(y) + roi.top] for x, y in r.raw.fingertips]
    return json.dumps(out)


def mask_bytes() -> bytes | None:
    """Last segmentation mask (ROI-sized, 1 byte/pixel) or None."""
    return None if _mask is None else _mask.tobytes()


def mask_shape() -> list[int]:
    return [] if _mask is None else list(_mask.shape)


def reset() -> None:
    _pipeline.reset()


def adjust_threshold(delta: int) -> int:
    return _pipeline.adjust_threshold(int(delta))


def version() -> str:
    return f"{__version__} | OpenCV {cv2.__version__} | NumPy {np.__version__}"
