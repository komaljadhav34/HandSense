# ✋ Real-Time Finger Counting & Gesture Recognition

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)](https://opencv.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)

A high-performance computer vision application that detects and counts hand fingers in real-time. This project offers two distinct approaches: **Geometric Analysis** (Fast, No Model) and **Deep Learning** (CNN-based, 1-10 counting).

---

## 🚀 Choose Your Mode

| Feature | **Geometric Analysis (v5.0)** | **Deep Learning (CNN)** |
| :--- | :--- | :--- |
| **Logic** | Convexity Defects & Geometric Voids | Convolutional Neural Network |
| **Finger Count** | 1 – 5 Fingers | 1 – 10 Fingers (Sign Language) |
| **Dependencies** | OpenCV, NumPy | TensorFlow, Keras, OpenCV |
| **Startup Time** | Instant | Requires Training / Loading |
| **Best For** | Low-latency natural counting | Complex sign language recognition |

---

## 🛠️ Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/your-username/real-time-finger-counting-opencv.git
   cd real-time-finger-counting-opencv
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚡ Option 1: Fast Geometric Mode (Default)
This mode uses robust contour analysis to count the "valleys" between fingers. It requires no training and works out-of-the-box.

### How to Run
```bash
python code/model_for_gesture.py
```

### Controls
*   **`r`**: Reset/Recalibrate background (Use this if lighting changes).
*   **`+/-`**: Adjust segmentation threshold (Increase if you see noise).
*   **`d`**: Toggle Debug Window (See what the computer sees).
*   **`q`**: Quit application.

### 📸 Demo
<div align="center">
  <img src="assets/finger1.png" width="180" />
  <img src="assets/finger2.png" width="180" />
  <img src="assets/finger3.png" width="180" />
  <img src="assets/finger4.png" width="180" />
  <img src="assets/finger5.png" width="180" />
</div>

---

## 🧠 Option 2: Deep Learning Mode (Advanced)
This mode allows you to train a custom CNN to recognize numbers 1–10. It is more robust to hand orientation but requires a dataset.

### Workflow
1.  **Collect Data**: Run `python code/create_gesture_data.py` to capture your own hand shapes.
2.  **Train Model**: Run `python code/DataFlair_trainCNN.py` to train the `gesture_cnn` architecture.
3.  **Inference**: The model saves as `best_model_dataflair3.h5`.

> [!NOTE]
> The CNN approach is best for recognizing specific hand shapes (like ASL numbers), while the Geometric approach is better for natural finger counting.

---

## 📂 Project Structure
```text
├── assets/                 # Demo images and icons
├── code/
│   ├── model_for_gesture.py # Main live script (Geometric Mode)
│   ├── create_gesture_data.py# Dataset collection tool
│   ├── DataFlair_trainCNN.py # Training pipeline for CNN
│   └── t.py                 # Version check utility
├── requirements.txt         # Project dependencies
└── README.md                # You are here!
```

---

## 🔍 How it Works (Geometric Analysis)
The system follows a 4-step pipeline:
1.  **Background Subtraction**: Uses `cv2.accumulateWeighted` to learn the background and isolate the hand.
2.  **Thresholding & Morphing**: Applies `MORPH_OPEN` and `MORPH_CLOSE` to remove noise.
3.  **Convex Hull**: Finds the smallest convex set containing the hand contour.
4.  **Convexity Defects**: Identifies the "valleys" between fingers. By counting these valleys (defects) with a specific angle filter (< 90°), we determine the number of fingers.

---

## ⚠️ Troubleshooting
*   **Noise in the box?** Press `+` to increase the threshold.
*   **Hand not detected?** Ensure your background is relatively static and press `r` to recalibrate.
*   **Lighting matters!** Even lighting works best. Avoid strong backlighting.

---
<div align="center">
  Developed with ❤️ using OpenCV and TensorFlow
</div>