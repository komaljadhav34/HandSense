<div align="center">

# ✋ HandSense

### Real-time finger counting and gesture recognition with computer vision

**Classical geometry for fast counting with no model · an optional CNN you train on your own gestures · runs in the browser via WebAssembly · tested and packaged**

### 👉 [**Try the live demo**](https://komaljadhav34.github.io/HandSense/) : no install, runs in your browser, and your camera never leaves your device

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x%20%7C%205.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Tests](https://img.shields.io/badge/tests-87%20passing-brightgreen?logo=pytest&logoColor=white)](#-testing)
[![Live demo](https://img.shields.io/badge/demo-live-ff3d7f?logo=googlechrome&logoColor=white)](https://komaljadhav34.github.io/HandSense/)
[![Test & deploy](https://github.com/komaljadhav34/HandSense/actions/workflows/pages.yml/badge.svg)](https://github.com/komaljadhav34/HandSense/actions/workflows/pages.yml)

<img src="assets/synthetic_counts.png" width="640" alt="HandSense counting 0 to 5 fingers" />

<sub>Output of the current version on the synthetic hands from the test suite: hand outline, one marker per finger, and the smoothed count.</sub>

</div>

---

## 🎯 Overview

HandSense watches a region of the webcam image, separates the hand from the background and
counts the raised fingers **frame by frame**. It offers two recognition approaches:

| | **Geometric mode** (default) | **CNN mode** (optional) |
| :--- | :--- | :--- |
| Technique | Background subtraction → contour → convex hull → convexity defects | Convolutional neural network on hand-mask images |
| Output | **0 – 5** fingers | Any gesture classes you train (e.g. 1 – 10) |
| Training | None: works as soon as it starts | Built-in tools to collect data and train |
| Dependencies | OpenCV + NumPy | + TensorFlow / Keras |

## ✨ Highlights

- **Live in the browser, free.** The project's own Python + OpenCV pipeline runs client-side through **Pyodide (WebAssembly)** in a Web Worker. It is hosted on GitHub Pages with no server, and the video stays on the user's device. In automated browser tests it took **6 – 18 ms per frame** (local build and the live site).
- **Real-time** processing at the webcam's frame rate, with a live outline, fingertip markers and a count that stays steady.
- **Tells a fist (0) from one finger (1)** with a palm-circle test based on a distance transform. Plain convexity-defect counters can't.
- **Scale-aware finger detection.** Valley depth is measured relative to hand size, so counting works near or far from the camera.
- **Full ML workflow in one package:** `handsense-collect` → `handsense-train` → `handsense --mode cnn`, all built on the **same preprocessing code**, so training images match what the model sees live.
- **Reliable camera handling.** It reconnects after camera dropouts, scales the detection box to any camera resolution, and exits with clear error codes instead of hanging.
- **Runs without a screen.** `--headless` mode and video-file input let it run in scripts and CI.
- **87 automated tests** that need no webcam. They generate synthetic hands and videos to cover the vision pipeline, the CLI, camera failures and a complete collect → train → infer run.
- **Works with OpenCV 4.x and 5.x,** both verified by the test suite.

## 🧰 Tech stack

| Area | Tools |
| :--- | :--- |
| Language | Python 3.10+ (type hints, dataclasses) |
| Computer vision | OpenCV: background modelling, morphology, contours, convex hulls, distance transform |
| Deep learning | TensorFlow / Keras 3: CNN, `tf.data` pipelines, data augmentation, callbacks |
| Numerics & plots | NumPy, Matplotlib |
| Testing | pytest: parametrised, end-to-end and fault-injection tests |
| Web | Pyodide (CPython + OpenCV compiled to WebAssembly), Web Workers, `getUserMedia`, Canvas 2D |
| Testing | Playwright browser test with a synthetic fake webcam |
| Packaging & CI/CD | `pyproject.toml`, `src/` layout, optional extras, console entry points, GitHub Actions → GitHub Pages |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Webcam / video file<br/><i>camera.py</i>] --> B[ROI crop + grayscale + blur<br/><i>vision.py</i>]
    B --> C{Background<br/>learned?}
    C -- no --> D[Update running-average<br/>background model]
    C -- yes --> E[Background subtraction<br/>threshold + morphology]
    E --> F[Largest contour = hand]
    F --> G[Geometric counter<br/>convexity defects + palm circle]
    F --> H[Square mask crop 64×64<br/>→ CNN classifier<br/><i>cnn.py</i>]
    G --> I[7-frame majority-vote smoothing]
    I --> J[Overlay / log output<br/><i>app.py</i>]
    H --> J
```

The desktop app (`app.py`), the data collector (`collect.py`), the **browser demo** (`web/`) and the
tests all use the same frame-processing code (`pipeline.py`), and every tunable value is defined once in `config.py`.

---

## 🌐 Live demo

**[https://komaljadhav34.github.io/HandSense/](https://komaljadhav34.github.io/HandSense/)**

<div align="center">
<img src="assets/web_demo.png" width="720" alt="HandSense live demo in the browser" />

<sub>The live web app in Microsoft Edge, captured during the automated browser test, which feeds a synthetic hand video in as the webcam.</sub>
</div>

**How it works:** the page loads Pyodide and the project's real `handsense.vision` and
`handsense.pipeline` modules into a **Web Worker**. Each camera frame is sent to the worker, runs
through the same Python/OpenCV code as the desktop app, and the result is drawn on a canvas.
No server and no uploads: hosting is a static GitHub Pages site, deployed by GitHub Actions after the tests pass.

- The first visit downloads about 24 MB (the Python runtime, OpenCV and NumPy); the browser caches it for later visits.
- Needs a browser with WebAssembly and camera support; tested in Microsoft Edge (Chromium).
- Geometric mode only: the CNN needs a model you train locally.

Run the demo locally:
```bash
python web/build_site.py --serve      # then open http://localhost:8000
```

---

## 🚀 Quick start

```bash
git clone https://github.com/komaljadhav34/HandSense.git
cd HandSense
python -m venv .venv
.venv\Scripts\activate             # macOS / Linux: source .venv/bin/activate

pip install -e .                   # geometric mode (OpenCV + NumPy)
handsense                          # launch the live finger counter
```

1. Keep your hand **out** of the blue box for about 2 seconds while the background is learned.
2. Put your hand in the box, fingers up and wrist from the bottom, and the count appears above the box.

| Key | Action |
| :--- | :--- |
| `r` | Recalibrate the background |
| `+` / `-` | Adjust the segmentation threshold |
| `d` | Show or hide the segmentation (hand mask) window |
| `q` / `Esc` | Quit |

<details>
<summary><b>All command-line options</b></summary>

| Option | Default | Description |
| :--- | :--- | :--- |
| `--mode {geometric,cnn}` | `geometric` | Recognition mode |
| `--camera N` | `0` | Webcam index |
| `--source FILE` | – | Read a video file instead of a webcam |
| `--threshold N` | `25` | Initial segmentation threshold, 5 – 150 |
| `--bg-frames N` | `50` | Frames used to learn the background |
| `--model PATH` | `models/gesture_cnn.keras` | CNN model (CNN mode) |
| `--labels PATH` | `models/label_map.json` | Label map (CNN mode) |
| `--no-debug` | off | Don't open the segmentation window |
| `--no-mirror` | off | Don't mirror the image |
| `--headless` | off | No windows; result changes are written to the log |
| `--max-frames N` | – | Stop after N frames |
| `--log-level LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

**Exit codes:** `0` success · `1` camera or video-source error · `2` invalid arguments, or a missing or unusable CNN model.

```text
$ handsense --headless
[INFO] frame 1: calibrating
[INFO] frame 51: no_hand
[INFO] frame 74: 3        <- appears when a hand showing 3 fingers enters the box
```
</details>

---

## 🧠 CNN mode: train on your own gestures

```bash
pip install -e ".[cnn]"

handsense-collect --classes 1-10 --images 300   # 1. capture labelled hand masks
handsense-train                                 # 2. train the CNN
handsense --mode cnn                            # 3. run it live, e.g. "Three (97%)"
```

No pre-trained model ships with the project. The model learns **your** gestures.

- **Collection.** Images are saved as lossless, square, black-and-white PNGs, produced by the same segmentation as the live app. Press `SPACE` to start or pause capturing, `+`/`-` to change class and `s` to switch between the train and test split. Existing files are never overwritten, so you can stop and resume a session.
- **Training.** The network has three Conv + BatchNorm + MaxPool blocks and a dense head with dropout. It trains on a `tf.data` pipeline with rotation, shift and zoom augmentation, plus checkpointing, learning-rate scheduling and early stopping. If there is no test split, a validation split is held out automatically. Class folders are ordered numerically (1, 2, … 10, not 1, 10, 2).
- **Safe model updates.** The model, label map and training-curve plot are written to a temporary folder and only replace the previous model after training succeeds.
- **Checks at load time.** The app confirms the model's number of outputs and its input size match `label_map.json` before it starts.

<details>
<summary><b>Collector and trainer options</b></summary>

**`handsense-collect`**

| Option | Default | Description |
| :--- | :--- | :--- |
| `--classes SPEC` | `1-10` | Classes to collect, e.g. `1-10`, `0-5`, `0,2,5` |
| `--images N` | `300` | Target images per class, per split |
| `--out DIR` | `data/dataset` | Dataset root |
| `--camera N` / `--source FILE` | `0` / – | Webcam index or video file |
| `--interval SEC` | `0.05` | Minimum time between saved images (ignored with `--source`) |
| `--autostart` | off | Start capturing without pressing SPACE |
| `--headless` | off | No windows (implies `--autostart`) |
| `--max-frames N` | – | Stop after N frames |

**`handsense-train`**

| Option | Default | Description |
| :--- | :--- | :--- |
| `--data DIR` | `data/dataset` | `<root>/train/<class>/` (+ optional `test/`) or `<root>/<class>/` |
| `--kaggle SLUG` | – | Download a dataset with `kagglehub` instead (untested; needs Kaggle credentials) |
| `--out DIR` | `models` | Output folder |
| `--epochs` / `--batch` / `--lr` | `20` / `32` / `0.001` | Training hyper-parameters |
| `--val-split` / `--seed` | `0.2` / `42` | Validation fraction and random seed |

`data/` and `models/` are created relative to the folder the commands are run from.
</details>

---

## 🔍 How the geometric counter works

| Step | Technique | Detail |
| :--- | :--- | :--- |
| 1. Region of interest | Crop + rescale | Blue box at x 150–450, y 100–400 of a 640×480 frame; scaled for other resolutions |
| 2. Preprocess | Grayscale + Gaussian blur | 9×9 kernel to suppress sensor noise |
| 3. Background model | `cv2.accumulateWeighted` | Running average over the first 50 frames |
| 4. Segmentation | Abs-diff → threshold → open/close | Largest blob ≥ 3000 px² is the hand |
| 5. Finger valleys | Convex hull + convexity defects | Angle < 90°, depth > max(12 px, 10% of hand height), pointing into the hand → *N* valleys = *N + 1* fingers |
| 6. Zero vs one | Distance transform | Palm = largest inscribed circle; reach ≥ 1.8 × palm radius → 1 finger, else a fist (0) |
| 7. Stability | Majority vote | Most common count over the last 7 frames |

All thresholds live in [`src/handsense/config.py`](src/handsense/config.py).

---

## 🛠️ Engineering highlights

I found and fixed each of these while testing the original prototype. Every fix has a test that checks it.

| Problem in the prototype | Solution |
| :--- | :--- |
| Crashed on OpenCV 5.x as soon as a hand appeared (new array shape) | Handle both the 4.x and 5.x output formats; both are tested |
| A fist was reported as "1"; one fingertip marker was always missing | Palm-circle zero detection; one marker per counted finger |
| Looped forever at 100% CPU if the webcam was unplugged | Resilient reader: retries, reconnects, then a clean exit (code `1`) |
| Crashed if the camera ignored the requested 640×480 resolution | ROI scaled to the real frame size; background relearned on resolution change |
| Data collector overwrote earlier images when switching class | Numbering resumes after the highest existing file |
| Training validated on its own training data, so accuracy meant nothing | Separate test split or held-out validation split |
| Old model deleted before training, so a failed run lost it | Temporary-folder training, model replaced only on success |
| BatchNorm statistics did not converge on small personal datasets (100% train vs 63% validation) | Tuned BatchNorm momentum, caught by the end-to-end test |
| Logic and constants copied between scripts and drifting apart | One shared package, one config, one processing pipeline |

---

## 🧪 Testing

```bash
pip install -e ".[dev]"
pytest -m "not slow"    # 86 tests, about 1 minute
pytest                  # 87 tests, including CNN training
```

The test suite draws **synthetic hands** (0 – 5 fingers at several sizes, tilts and positions) and
writes **synthetic videos**, so everything runs without a camera:

- **Vision:** finger counts and fingertip markers in 24 cases (0 – 5 fingers × 4 poses), segmentation, background model, ROI scaling (320×240 up to 1920×1080)
- **Compatibility:** both the OpenCV 4.x and 5.x output formats
- **CLI:** real video files run end-to-end; reported counts, exit codes and argument validation
- **Fault injection:** dead, flaky and unopenable cameras
- **Resolution independence:** counting at 320×240 and 1280×720 with thresholds scaled automatically
- **Data tooling:** no overwriting, resuming, lossless square PNG output
- **End-to-end ML:** collect → train → classify live frames correctly
- **Browser end-to-end** (`tests/browser_e2e.py`, run separately): Playwright opens the live web app in Edge with a synthetic hand video as a **fake webcam**, and checks that the in-browser pipeline reports the counts 2 → 5 → 0 → 3 → 1 → 4 in order

```bash
pip install playwright
python tests/browser_e2e.py            # local build in Microsoft Edge; --channel chrome for Chrome
python tests/browser_e2e.py --url https://komaljadhav34.github.io/HandSense/   # the live site
```

**CI/CD:** every push runs the fast suite on GitHub Actions (Windows) and, on `main`, publishes the live demo to GitHub Pages.

**Verified on:** Windows 11 · Python 3.12.10 · OpenCV 5.1.0 and 4.14.0 · NumPy 2.3.5 · TensorFlow 2.22.1 / Keras 3.16.0.

---

## 📂 Project structure

```text
HandSense/
├── src/handsense/
│   ├── app.py          # live UI, keyboard controls, CLI          → `handsense`
│   ├── collect.py      # dataset collection tool                  → `handsense-collect`
│   ├── train.py        # CNN training pipeline                    → `handsense-train`
│   ├── pipeline.py     # per-frame state machine: calibrate → segment → count / classify
│   ├── vision.py       # ROI, background model, segmentation, finger counting, crops
│   ├── camera.py       # webcam / video reader with reconnect logic
│   ├── cnn.py          # model + label-map loading and validation, inference
│   ├── config.py       # single source of truth for all settings
│   └── __main__.py     # `python -m handsense`
├── web/                # live browser demo (Pyodide + Web Worker + Canvas)
│   ├── index.html, app.js, style.css
│   ├── worker.js       # loads Pyodide + OpenCV, runs the pipeline off the UI thread
│   ├── web_bridge.py   # Python glue: RGBA frames in, JSON results out
│   └── build_site.py   # assembles the static site into _site/ (local + CI)
├── tests/              # 87 pytest tests, synthetic hand / video generator, browser E2E
├── .github/workflows/  # CI: tests, then deploy to GitHub Pages
├── assets/             # README images
├── pyproject.toml      # metadata, dependencies, extras, entry points, pytest config
└── README.md
```

---

## ⚠️ Limitations & next steps

**Current limitations**
- Counting accuracy is verified on **synthetic** hands. On a real webcam, the automated checks cover calibration and empty-scene behaviour only. Real-world accuracy depends on lighting and background.
- Segmentation relies on brightness differences, so the hand should **contrast with the background**.
- The background is learned once. Moving the camera or changing the lighting needs a recalibration (`r`).
- One hand, fingers pointing up; the geometric mode counts up to 5.
- The desktop app has been tested on Windows only. The web demo has been tested in Microsoft Edge.

**Possible next steps**
- Adaptive or colour-based background modelling for cluttered scenes
- Landmark-based hand tracking for orientation-independent counting
- Run CI on macOS and Linux as well
- Offline support (PWA) so the web demo works without a network after the first visit

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | What to try |
| :--- | :--- |
| Hand missing or only partly outlined | Use a background that contrasts with your skin, or press `-`; check the segmentation window |
| Speckles or false detections | Press `+`; keep the camera still; press `r` after changes |
| Wrong camera | `handsense --camera 1` |
| "Cannot open video source" | Check the webcam isn't in use by another app, or check the `--source` path |
| `--mode cnn`: "Model not found" | Run `handsense-collect`, then `handsense-train` |
| TensorFlow import error | Install with `pip install -e ".[cnn]"`, which keeps NumPy below 2.4 |
</details>

<details>
<summary><b>Screenshots of the previous version (v5)</b></summary>

Real-webcam screenshots from before the refactor. The detection approach and on-screen layout are the
same; the window titles and status text have changed, and v5 drew one fingertip marker fewer than the count.

<div align="center">
  <img src="assets/finger1.png" width="160" />
  <img src="assets/finger2.png" width="160" />
  <img src="assets/finger3.png" width="160" />
  <img src="assets/finger4.png" width="160" />
  <img src="assets/finger5.png" width="160" />
</div>
</details>

---

<div align="center">

Built with Python, OpenCV and TensorFlow by [@komaljadhav34](https://github.com/komaljadhav34)

</div>
