"""Unit and integration tests for the Video Facial Expression Detector pipeline."""

import os
from pathlib import Path
import numpy as np
import pytest

from core.face_detector import FaceDetector
from core.emotion_model import EmotionModel
from core.smoothing import ExponentialMovingAverage
from core.utils import (
    correct_rotation,
    crop_face,
    draw_bounding_boxes,
    ensure_models_downloaded,
    get_video_metadata,
    resize_frame,
)
from core.analyzer import analyze_video


@pytest.fixture(scope="session")
def models():
    yunet_p, ferplus_p = ensure_models_downloaded("models")
    detector = FaceDetector(yunet_p, conf_threshold=0.6, min_face_size=30)
    emotion = EmotionModel(ferplus_p)
    return detector, emotion


def test_smoothing_ema():
    ema = ExponentialMovingAverage(alpha=0.5)
    assert ema.update(None) is None
    assert ema.update(100.0) == 100.0
    assert ema.update(50.0) == 75.0
    assert ema.update(None) is None
    assert ema.current == 75.0
    ema.reset()
    assert ema.current is None


def test_resize_frame():
    large_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized, scale = resize_frame(large_frame, max_side=960)
    assert max(resized.shape[:2]) == 960
    assert scale == 960 / 1920

    small_frame = np.zeros((400, 600, 3), dtype=np.uint8)
    resized_small, scale_small = resize_frame(small_frame, max_side=960)
    assert resized_small.shape == (400, 600, 3)
    assert scale_small == 1.0


def test_rotation_correction():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    rot90 = correct_rotation(frame, 90)
    assert rot90.shape == (200, 100, 3)
    rot180 = correct_rotation(frame, 180)
    assert rot180.shape == (100, 200, 3)
    rot270 = correct_rotation(frame, 270)
    assert rot270.shape == (200, 100, 3)
    rot0 = correct_rotation(frame, 0)
    assert rot0.shape == (100, 200, 3)


def test_crop_face():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    box = (50, 50, 40, 40)
    crop = crop_face(frame, box, margin_pct=0.10)
    assert crop is not None
    # 40 + 2 * (40 * 0.1) = 40 + 8 = 48
    assert crop.shape[0] == 48 and crop.shape[1] == 48

    # Edge clipping
    edge_box = (0, 0, 50, 50)
    crop_edge = crop_face(frame, edge_box, margin_pct=0.10)
    assert crop_edge is not None
    assert crop_edge.shape[0] > 0 and crop_edge.shape[1] > 0


def test_draw_bounding_boxes():
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    faces = [
        {"box": (50, 50, 80, 80), "happy_prob": 0.82},
        {"box": (150, 150, 80, 80), "happy_prob": 0.25},
    ]
    annotated = draw_bounding_boxes(frame, faces)
    assert annotated.shape == frame.shape
    # Ensure drawing happened (not all zeros)
    assert np.any(annotated > 0)


def test_emotion_model_classes(models):
    _, emotion = models
    dummy_crop = np.zeros((64, 64, 3), dtype=np.uint8)
    preds = emotion.predict(dummy_crop)
    assert len(preds) == 8
    assert "happiness" in preds
    assert "neutral" in preds
    assert abs(sum(preds.values()) - 1.0) < 1e-4


def test_video_analysis_synthetic(models):
    detector, emotion = models
    video_path = "test_videos/clip_1_face.mp4"
    if not os.path.exists(video_path):
        pytest.skip("Test video not found")

    results = list(analyze_video(video_path, detector, emotion, analysis_fps=5))
    assert len(results) > 0
    face_counts = [r.face_count for r in results]
    assert max(face_counts) >= 1
