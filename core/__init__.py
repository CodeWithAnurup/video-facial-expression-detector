"""Video Facial Expression Detector - Core Package."""

from core.face_detector import FaceDetector
from core.emotion_model import EmotionModel
from core.smoothing import ExponentialMovingAverage
from core.analyzer import analyze_video, FrameResult

__all__ = [
    "FaceDetector",
    "EmotionModel",
    "ExponentialMovingAverage",
    "analyze_video",
    "FrameResult",
]
