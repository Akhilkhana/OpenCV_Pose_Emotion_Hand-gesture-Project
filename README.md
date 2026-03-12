# 🎯 Real-Time Computer Vision Portfolio

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79%2B-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

A real-time computer vision application demonstrating **4 core CV capabilities** — all switchable on-the-fly using keyboard shortcuts. Built with Python, OpenCV, MediaPipe, and DeepFace.

---

## ✨ Features

| # | Feature | Model / Library | Highlights |
|---|---------|----------------|------------|
| 1 | **Pose Estimation** | MediaPipe Pose | 33 body landmarks, joint angle calculation |
| 2 | **Emotion Detection** | DeepFace | 7-class expression recognition with confidence bars |
| 3 | **Hand Gesture Recognition** | MediaPipe Hands | 5 gesture classes, supports 2 hands |
| 4 | **Image Segmentation** | MediaPipe Selfie Seg | Background blur / replace / silhouette modes |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Akhilkhana/cv-portfolio.git
cd cv-portfolio
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
# Default webcam
python main.py

# Specific camera index
python main.py --source 1

# Video file
python main.py --source path/to/video.mp4

# Custom background for segmentation
python main.py --bg path/to/background.jpg
```

---

## ⌨️ Controls

| Key | Action |
|-----|--------|
| `1` | Switch to Pose Estimation |
| `2` | Switch to Emotion Detection |
| `3` | Switch to Hand Gesture Recognition |
| `4` | Switch to Image Segmentation |
| `M` | Cycle segmentation mode (blur → replace → silhouette) |
| `S` | Save screenshot |
| `Q` / `Esc` | Quit |

---

## 🧠 Module Details

### 1. Pose Estimation (`modules/pose_estimation.py`)
- Detects **33 body landmarks** using MediaPipe Pose
- Computes **joint angles** (e.g., elbow flexion) in real time
- Suitable for fitness tracking, sports analytics, and rehabilitation apps

### 2. Emotion Detection (`modules/emotion_detection.py`)
- Classifies 7 emotions: `happy`, `sad`, `angry`, `fear`, `surprise`, `disgust`, `neutral`
- Runs DeepFace every N frames (configurable) for smooth FPS
- Displays a **per-emotion confidence bar chart** overlay alongside each face

### 3. Hand Gesture Recognition (`modules/hand_gesture.py`)
- Tracks **21 hand landmarks** per hand, supports up to 2 hands
- Rule-based classifier recognises: 👍 Thumbs Up, ✌️ Peace, ✊ Fist, 🖐 Open Hand, ☝️ Pointing
- Easily extensible with ML-based classifier for more gestures

### 4. Image Segmentation (`modules/image_segmentation.py`)
- Real-time **person/background separation** using MediaPipe Selfie Segmentation
- Three modes: **blur** (Gaussian), **replace** (custom or solid background), **silhouette**
- Press `M` to cycle modes without restarting

---

## 📁 Project Structure

```
cv-portfolio/
├── main.py                    # Entry point with mode switcher + HUD
├── requirements.txt
├── modules/
│   ├── __init__.py
│   ├── pose_estimation.py     # MediaPipe Pose
│   ├── emotion_detection.py   # DeepFace emotion classifier
│   ├── hand_gesture.py        # MediaPipe Hands + gesture rules
│   └── image_segmentation.py  # MediaPipe Selfie Segmentation
├── notebooks/
│   └── exploration.ipynb      # Experimentation & analysis
└── assets/
    └── demo/                  # Screenshots and demo GIFs
```

---

## 📊 Performance Notes

| Feature | Approx. FPS (CPU) | Approx. FPS (GPU) |
|---------|:-----------------:|:-----------------:|
| Pose Estimation | 25–30 | 45–60 |
| Emotion Detection | 10–15 | 30–40 |
| Hand Gesture | 25–30 | 45–60 |
| Image Segmentation | 20–25 | 40–55 |

> Tested on an Intel Core i7 CPU. DeepFace inference is the heaviest — frame skipping is enabled by default.

---

## 🔧 Tech Stack

- **[OpenCV](https://opencv.org/)** — frame capture, drawing, image processing
- **[MediaPipe](https://mediapipe.dev/)** — pose, hand, and selfie segmentation models
- **[DeepFace](https://github.com/serengil/deepface)** — facial attribute analysis
- **[NumPy](https://numpy.org/)** — vector math for angle calculations

---

## 🗺️ Roadmap

- [ ] Add ML-based gesture classifier (beyond rule-based)
- [ ] Multi-person emotion tracking
- [ ] Action recognition (squat counter, push-up counter)
- [ ] Web demo using Flask + WebSockets
- [ ] Docker container for easy deployment

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Akhil Khana**
- GitHub: [@Akhilkhana](https://github.com/Akhilkhana)
