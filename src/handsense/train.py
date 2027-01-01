"""
Train the gesture CNN used by ``--mode cnn``  (command: ``handsense-train``).

Input: a dataset root with one sub-folder per class (numeric names), either
    <root>/train/<class>/*.png  (+ optional <root>/test/<class>/*.png)
or  <root>/<class>/*.png        (a validation split is carved out automatically)

Outputs (``models/`` by default): gesture_cnn.keras, label_map.json,
training_history.png. The previous model is only replaced after training
succeeds.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .config import DATASET_ROOT, GESTURE_NAMES, MODELS_DIR, Settings  # noqa: E402

log = logging.getLogger("handsense.train")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ──────────────────────────────────────────────────────────────────────────────
# Dataset discovery
# ──────────────────────────────────────────────────────────────────────────────

def _class_dirs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [d for d in folder.iterdir()
            if d.is_dir() and any(f.suffix.lower() in IMG_EXTS for f in d.iterdir())]


def sort_class_names(names: list[str]) -> list[str]:
    """Numeric names sort numerically ("2" before "10"); others alphabetically."""
    return sorted(names, key=lambda n: (0, int(n), "") if n.isdigit() else (1, 0, n))


def find_splits(root: Path) -> tuple[Path, Path | None]:
    """Locate (train_dir, test_dir_or_None) under `root` (searched recursively)."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    for dirpath, dirnames, _ in os.walk(root):
        d = Path(dirpath)
        lower = {n.lower(): n for n in dirnames}
        if "train" in lower and _class_dirs(d / lower["train"]):
            test = next((d / lower[n] for n in ("test", "val", "validation") if n in lower), None)
            return d / lower["train"], (test if test and _class_dirs(test) else None)
        if len(_class_dirs(d)) >= 2:
            return d, None
    raise FileNotFoundError(
        f"No class folders with images found under {root}. "
        "Run handsense-collect first.")


def kaggle_download(slug: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("kagglehub not installed: pip install kagglehub") from exc
    log.info("Downloading Kaggle dataset %s ...", slug)
    return Path(kagglehub.dataset_download(slug))


# ──────────────────────────────────────────────────────────────────────────────
# Data pipeline
# ──────────────────────────────────────────────────────────────────────────────

def build_datasets(train_dir: Path, test_dir: Path | None, img_size: int,
                   batch: int, val_split: float, seed: int):
    import keras
    import tensorflow as tf

    names = sort_class_names([d.name for d in _class_dirs(train_dir)])
    if len(names) < 2:
        raise ValueError(f"Need at least 2 classes, found {names} in {train_dir}")
    if test_dir is not None:
        missing = set(names) - {d.name for d in _class_dirs(test_dir)}
        if missing:
            log.warning("Test split lacks classes %s; using a validation split instead.",
                        sorted(missing))
            test_dir = None

    common = dict(labels="inferred", label_mode="categorical", class_names=names,
                  color_mode="grayscale", image_size=(img_size, img_size),
                  batch_size=batch, interpolation="area", seed=seed)
    if test_dir is not None:
        train = keras.utils.image_dataset_from_directory(train_dir, shuffle=True, **common)
        val = keras.utils.image_dataset_from_directory(test_dir, shuffle=False, **common)
    else:
        log.info("No separate test split - holding out %.0f%% for validation.", val_split * 100)
        train = keras.utils.image_dataset_from_directory(
            train_dir, shuffle=True, validation_split=val_split, subset="training", **common)
        val = keras.utils.image_dataset_from_directory(
            train_dir, shuffle=False, validation_split=val_split, subset="validation", **common)

    augment = keras.Sequential([
        keras.layers.RandomRotation(0.03, fill_mode="constant"),
        keras.layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
        keras.layers.RandomZoom(0.1, fill_mode="constant"),
    ], name="augment")
    # no horizontal flip: mirrored hand shapes are different gestures

    def scale(x, y):
        return tf.cast(x, tf.float32) / 255.0, y     # == vision.to_model_input

    train = (train.map(scale, num_parallel_calls=tf.data.AUTOTUNE)
                  .map(lambda x, y: (augment(x, training=True), y),
                       num_parallel_calls=tf.data.AUTOTUNE)
                  .prefetch(tf.data.AUTOTUNE))
    val = val.map(scale, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)
    return train, val, names


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, img_size: int, lr: float = 1e-3, dropout: float = 0.35):
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(img_size, img_size, 1)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),  # 0.99 never converges on small datasets
        layers.MaxPool2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),  # 0.99 never converges on small datasets
        layers.MaxPool2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(momentum=0.9),  # 0.99 never converges on small datasets
        layers.MaxPool2D(),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(num_classes, activation="softmax"),
    ], name="gesture_cnn")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def write_label_map(path: Path, names: list[str], img_size: int) -> None:
    labels = {str(i): GESTURE_NAMES.get(int(n), n) if n.isdigit() else n
              for i, n in enumerate(names)}
    path.write_text(json.dumps({"labels": labels, "class_names": names,
                                "img_size": img_size, "color_mode": "grayscale"},
                               indent=2), encoding="utf-8")


def plot_history(history, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")          # never block / never need a display
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ("accuracy", "loss")):
        ax.plot(history.history.get(key, []), label=f"train {key}")
        ax.plot(history.history.get(f"val_{key}", []), label=f"val {key}")
        ax.set_title(key.title()); ax.set_xlabel("Epoch"); ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def train(data_root: Path, out_dir: Path, epochs: int = 20, batch: int = 32,
          lr: float = 1e-3, val_split: float = 0.2, seed: int = 42) -> dict:
    import keras

    keras.utils.set_random_seed(seed)
    img_size = Settings().img_size
    train_dir, test_dir = find_splits(data_root)
    log.info("Train dir: %s", train_dir)
    log.info("Test dir:  %s", test_dir or "(validation split)")
    train_ds, val_ds, names = build_datasets(train_dir, test_dir, img_size, batch,
                                             val_split, seed)
    log.info("Classes (index order): %s", names)

    model = build_model(len(names), img_size, lr)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp = Path(tmp)
        ckpt = tmp / "gesture_cnn.keras"
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs, verbose=2,
            callbacks=[
                keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy",
                                                save_best_only=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                                  patience=3, min_lr=1e-5),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                              restore_best_weights=True),
            ])
        if not ckpt.exists():
            model.save(ckpt)
        best = keras.models.load_model(ckpt)
        loss, acc = best.evaluate(val_ds, verbose=0)
        write_label_map(tmp / "label_map.json", names, img_size)
        plot_history(history, tmp / "training_history.png")
        # atomically promote new artefacts only after everything succeeded
        for name in ("gesture_cnn.keras", "label_map.json", "training_history.png"):
            shutil.move(str(tmp / name), str(out_dir / name))
    log.info("Validation accuracy %.2f%%  loss %.4f", acc * 100, loss)
    log.info("Saved model + label map to %s", out_dir)
    return {"accuracy": float(acc), "loss": float(loss), "classes": names}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the HandSense gesture CNN")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data", default=str(DATASET_ROOT), help="dataset root folder")
    src.add_argument("--kaggle", help="Kaggle dataset slug to download and use")
    ap.add_argument("--out", default=str(MODELS_DIR), help="output folder")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if args.epochs < 1 or args.batch < 1 or not 0 < args.val_split < 1:
        log.error("epochs/batch must be >= 1 and 0 < val-split < 1")
        return 2
    root = kaggle_download(args.kaggle) if args.kaggle else Path(args.data)
    try:
        train(root, Path(args.out), args.epochs, args.batch, args.lr,
              args.val_split, args.seed)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
