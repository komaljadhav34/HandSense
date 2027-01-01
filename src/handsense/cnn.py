"""CNN gesture classifier (optional; requires TensorFlow)."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

from .vision import to_model_input

log = logging.getLogger(__name__)


class ModelNotAvailable(RuntimeError):
    pass


def load_label_map(path: str | os.PathLike) -> tuple[dict[int, str], int]:
    path = Path(path)
    if not path.is_file():
        raise ModelNotAvailable(f"Label map not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = {int(k): str(v) for k, v in data["labels"].items()}
        img_size = int(data["img_size"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ModelNotAvailable(f"Corrupt label map {path}: {exc}") from exc
    if not labels:
        raise ModelNotAvailable(f"Label map {path} contains no classes")
    return labels, img_size


class GestureClassifier:
    """Callable: binary square crop -> (label, confidence)."""

    def __init__(self, model_path: str | os.PathLike, label_map_path: str | os.PathLike):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise ModelNotAvailable(
                f"Model not found: {model_path}\n"
                "Train one first:  handsense-collect  then  handsense-train")
        self.labels, self.img_size = load_label_map(label_map_path)
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import keras  # noqa: WPS433 (lazy: TF is an optional dependency)
        except ImportError as exc:
            raise ModelNotAvailable(
                "TensorFlow is not installed: pip install -e \".[cnn]\"") from exc
        self.model = keras.models.load_model(model_path, compile=False)
        n_out = int(self.model.output_shape[-1])
        if n_out != len(self.labels):
            raise ModelNotAvailable(
                f"Model has {n_out} outputs but label map has {len(self.labels)} classes")
        in_shape = self.model.input_shape
        if tuple(in_shape[1:3]) != (self.img_size, self.img_size):
            raise ModelNotAvailable(
                f"Model input {in_shape} does not match label map img_size {self.img_size}")
        log.info("Loaded CNN %s (%d classes)", model_path, n_out)

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        x = to_model_input(crop, self.img_size)
        probs = self.model(x, training=False).numpy()[0]
        idx = int(np.argmax(probs))
        return self.labels.get(idx, str(idx)), float(probs[idx])
