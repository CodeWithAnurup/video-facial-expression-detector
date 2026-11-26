# Video Facial Expression Detector (Phase 1)

A CPU-optimized Streamlit application that detects faces in uploaded videos and tracks emotional distribution (Happy % vs. Not-Happy %) in real time.

## Architecture

- **Face Detection:** OpenCV YuNet ONNX (`cv2.FaceDetectorYN`) — ultra-lightweight, runs at native C++ speeds on CPU.
- **Emotion Recognition:** FER+ ONNX (`emotion-ferplus-8.onnx`) — 8 canonical emotion classes evaluated via ONNX Runtime CPU.
- **Temporal Smoothing:** Exponential Moving Average (EMA) to eliminate frame-to-frame jitter.
- **Phase 2 Hooks:** `EmotionModel.predict` returns all 8 emotion probabilities (`neutral`, `happiness`, `surprise`, `sadness`, `anger`, `disgust`, `fear`, `contempt`), which are aggregated per frame and exported to the output CSV.

## Project Structure

```text
├── app.py                  # Streamlit UI, metrics, and download handlers
├── core/
│   ├── __init__.py         # Core package exports
│   ├── face_detector.py    # FaceDetector class (OpenCV YuNet ONNX)
│   ├── emotion_model.py    # EmotionModel class (FER+ ONNX)
│   ├── analyzer.py         # Generator-based video analysis pipeline
│   ├── smoothing.py        # ExponentialMovingAverage helper
│   └── utils.py            # Video metadata, rotation, cropping, & model downloads
├── tests/
│   └── test_pipeline.py    # Automated unit and integration tests
├── .streamlit/
│   └── config.toml         # Streamlit upload size (200MB) & UI theme
├── requirements.txt        # Pinned dependencies (CPU-only)
└── README.md
```

## Quickstart & Deployment

```bash
python -m venv venv
venv\Scripts\activate   # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Deploy directly on **Streamlit Community Cloud** by connecting the repository; models auto-download into `./models/` on first launch.
