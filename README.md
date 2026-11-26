# 🎥 Video Facial Expression Detector

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20ONNX-green.svg)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU-orange.svg)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Community%20Cloud-red.svg)

A CPU-optimized, real-time computer vision application built with **Streamlit**, **OpenCV YuNet**, and **FER+ ONNX**. The app detects human faces across video frames, tracks live **Happy % vs. Not-Happy %** emotional proportions, visualizes smooth emotional trajectories over time, and exports complete datasets for multi-emotion research.

---

## 📸 Visual Walkthrough & Workflow

### 1️⃣ Step 1: Upload Video
Upload videos up to **1 GB** in MP4, MOV, AVI, MKV, or WEBM format. The upload interface is compact, responsive, and validates metadata instantly.

![Step 1: Upload Video](assets/01_upload.png)

---

### 2️⃣ Step 2: Interactive Video Trimming (Optional)
Trim long videos before running heavy analysis. Features dual-handle timestamp range selection, an interactive seek preview slider with live frame rendering, and quick export.

![Step 2: Video Trimming](assets/02_trim.png)

---

### 3️⃣ Step 3: Real-Time Live Facial Expression Analysis
Streams live annotated video frames with bounding boxes color-coded by sentiment (Green for Happy, Red for Not-Happy) and displays instantaneous face counts, percentage distributions, and live trajectory charts.

![Step 3: Live Analysis](assets/03_live_analysis.png)

---

### 4️⃣ Handling No-Face Frames Gracefully
When a subject steps away or faces are temporarily occluded, metrics cleanly display `No face detected` (N/A) without skewing analytical metrics or zero-filling emotional data.

![Handling No-Face Moments](assets/04_no_face_detected.jpg)

---

### 5️⃣ Step 4: Summary Analytics & Dataset Export
Provides post-analysis high-level KPIs (Average Happy %, Max Faces Seen, % of Time Happy, Face Visibility Rate), full emotional trajectory visualizations, and 1-click CSV export containing moment-by-moment timestamps and raw emotion probability vectors.

![Step 4: Summary Report and CSV Export](assets/05_summary_report.png)

---

## ⚡ Technical Highlights

- **Ultra-Fast CPU Face Detection:** Uses **OpenCV YuNet ONNX** (`cv2.FaceDetectorYN`) configured with dynamic resolution resizing and confidence thresholding.
- **Pre-Trained Emotion Classifier:** Evaluated via **FER+ ONNX** (8 emotion classes: *neutral, happiness, surprise, sadness, anger, disgust, fear, contempt*).
- **Temporal EMA Smoothing:** Exponential moving average prevents erratic frame-to-frame fluctuations.
- **Embedded FFmpeg Engine:** Bundles `imageio-ffmpeg` for zero-configuration, fast video trimming with automated 720p resolution clamping.
- **Phase 2 Ready:** Every export includes granular probability distributions across all 8 canonical emotional states.

---

## 📂 Project Structure

```text
├── app.py                  # Main Streamlit application & interactive UI
├── core/
│   ├── __init__.py         # Core module definitions
│   ├── analyzer.py         # Generator-based frame streaming pipeline
│   ├── face_detector.py    # OpenCV YuNet ONNX face detector
│   ├── emotion_model.py    # FER+ ONNX 8-class emotion classifier
│   ├── smoothing.py        # Exponential Moving Average (EMA) processor
│   ├── utils.py            # Bounding box drawing, resizing & model fetcher
│   └── video_trim.py       # High-performance FFmpeg video trimming engine
├── assets/                 # UI screenshots and project documentation previews
├── tests/
│   └── test_pipeline.py    # Automated test suite (7/7 passing tests)
├── .streamlit/
│   └── config.toml         # Streamlit server config (1024 MB max upload)
├── requirements.txt        # Pinned CPU-only dependencies
└── README.md               # Documentation & usage guide
```

---

## 🚀 Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/CodeWithAnurup/video-facial-expression-detector.git
cd video-facial-expression-detector
python -m venv venv
venv\Scripts\activate       # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Locally
```bash
streamlit run app.py
```
> **Note:** Required ONNX models are automatically downloaded into `./models/` on the first launch.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Fork or push this repository to your GitHub account.
2. Sign in to **[share.streamlit.io](https://share.streamlit.io)** with GitHub.
3. Select **Create app**, choose `app.py` as the entry point, and click **Deploy**.
