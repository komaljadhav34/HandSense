"""Single source of truth for every tunable shared by collection, training
and inference. Keeping these in one place guarantees the dataset tool and
the live recogniser always use an identical preprocessing pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Reference frame size the ROI below is expressed in. If the camera delivers
# a different resolution the ROI is rescaled proportionally (see vision.fit_roi).
REF_FRAME_W = 640
REF_FRAME_H = 480


@dataclass(frozen=True)
class ROI:
    top: int = 100
    bottom: int = 400
    left: int = 150
    right: int = 450

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass
class Settings:
    roi: ROI = field(default_factory=ROI)

    # segmentation
    seg_threshold: int = 25
    seg_threshold_min: int = 5
    seg_threshold_max: int = 150
    min_contour_area: int = 3000          # px^2 inside the ROI
    bg_frames: int = 50                   # frames used to learn the background
    accum_weight: float = 0.5
    blur_kernel: int = 9
    morph_kernel: int = 3

    # finger counting
    max_defect_angle_deg: float = 90.0    # valley angle between two fingers
    min_defect_depth_px: float = 12.0     # absolute floor for valley depth
    min_defect_depth_ratio: float = 0.10  # ...or this fraction of hand height
    single_finger_ratio: float = 1.8      # tip distance / palm radius for "1"
    smoothing_window: int = 7

    # camera robustness
    max_consecutive_read_failures: int = 30
    reconnect_attempts: int = 3

    # CNN / dataset
    img_size: int = 64
    crop_pad: int = 10


DEFAULT_SETTINGS = Settings()

# Runtime artefacts live in the working directory (git-ignored), not the package.
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "gesture_cnn.keras"
LABEL_MAP_PATH = MODELS_DIR / "label_map.json"
DATASET_ROOT = Path("data") / "dataset"

GESTURE_NAMES = {
    0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five",
    6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten",
}
