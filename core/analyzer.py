"""Video analysis pipeline generator yielding live per-frame results."""

from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional
import cv2
import numpy as np

from core.face_detector import FaceDetector
from core.emotion_model import EmotionModel
from core.smoothing import ExponentialMovingAverage
from core.utils import (
    correct_rotation,
    crop_face,
    draw_bounding_boxes,
    get_video_metadata,
    resize_frame,
)


@dataclass
class FrameResult:
    """Result data for an individual analysed video moment."""

    frame_idx: int
    timestamp_sec: float
    face_count: int
    happy_pct_raw: Optional[float]
    happy_pct_smooth: Optional[float]
    not_happy_pct: Optional[float]
    annotated_frame_rgb: np.ndarray
    emotion_probs_avg: Dict[str, float]
    faces_detail: List[Dict[str, Any]] = field(default_factory=list)
    progress: float = 0.0
    is_last: bool = False


def analyze_video(
    video_path: str,
    face_detector: FaceDetector,
    emotion_model: EmotionModel,
    analysis_fps: int = 5,
    ema_alpha: float = 0.4,
    weighted_by_area: bool = False,
    max_side: int = 960,
    face_margin_pct: float = 0.10,
) -> Generator[FrameResult, None, None]:
    """Analyse video frames sequentially, yielding live results per analysed moment.

    Args:
        video_path: Path to video file.
        face_detector: FaceDetector instance.
        emotion_model: EmotionModel instance.
        analysis_fps: Target number of frames to analyse per video second (1-10).
        ema_alpha: Exponential moving average alpha parameter (0.1-1.0).
        weighted_by_area: If True, average face happy probabilities weighted by face box area.
        max_side: Maximum image dimension for analysis (default: 960).
        face_margin_pct: Extra padding margin for face crop (default: 0.10).

    Yields:
        FrameResult instances for each analysed frame.
    """
    metadata = get_video_metadata(video_path)
    video_fps = metadata["fps"]
    total_frames = metadata["total_frames"]
    rotation = metadata["rotation"]

    # Frame stride calculation to sample roughly analysis_fps frames per second
    stride = max(1, int(round(video_fps / max(1, analysis_fps))))

    ema = ExponentialMovingAverage(alpha=ema_alpha)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    current_frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Only analyse frames matching the stride interval
            if current_frame_idx % stride == 0:
                timestamp_sec = current_frame_idx / video_fps if video_fps > 0 else 0.0
                progress = (
                    min(1.0, current_frame_idx / total_frames)
                    if total_frames > 0
                    else 0.0
                )

                # Correct phone camera orientation metadata if present
                if rotation != 0:
                    frame = correct_rotation(frame, rotation)

                # Resize frame so longest dimension <= max_side
                resized_frame, _ = resize_frame(frame, max_side=max_side)

                # Detect faces
                detected_boxes = face_detector.detect(resized_frame)
                face_count = len(detected_boxes)

                faces_detail: List[Dict[str, Any]] = []
                happy_probs: List[float] = []
                areas: List[float] = []

                # Accumulator for all 8 emotions to support Phase 2
                all_emotion_accum: Dict[str, float] = {
                    e: 0.0 for e in emotion_model.EMOTIONS
                }

                if face_count > 0:
                    for x, y, w, h, score in detected_boxes:
                        face_crop = crop_face(
                            resized_frame, (x, y, w, h), margin_pct=face_margin_pct
                        )
                        if face_crop is None:
                            continue

                        emotions = emotion_model.predict(face_crop)
                        happy_p = emotions.get("happiness", 0.0)
                        box_area = float(w * h)

                        happy_probs.append(happy_p)
                        areas.append(box_area)

                        for emo, p in emotions.items():
                            all_emotion_accum[emo] += p

                        faces_detail.append(
                            {
                                "box": (x, y, w, h),
                                "score": score,
                                "happy_prob": happy_p,
                                "emotions": emotions,  # Phase 2 hook: all emotions per face
                            }
                        )

                # Compute frame-level metrics
                if len(happy_probs) > 0:
                    if weighted_by_area and sum(areas) > 0:
                        total_area = sum(areas)
                        frame_happy_prob = sum(
                            p * a for p, a in zip(happy_probs, areas)
                        ) / total_area
                    else:
                        frame_happy_prob = float(np.mean(happy_probs))

                    happy_pct_raw = frame_happy_prob * 100.0
                    happy_pct_smooth = ema.update(happy_pct_raw)
                    not_happy_pct = 100.0 - happy_pct_raw

                    # Average emotion probabilities across all faces
                    emotion_probs_avg = {
                        emo: float(val / len(happy_probs))
                        for emo, val in all_emotion_accum.items()
                    }
                else:
                    # Edge case: No faces detected
                    face_count = 0
                    happy_pct_raw = None
                    happy_pct_smooth = None
                    not_happy_pct = None
                    emotion_probs_avg = {e: 0.0 for e in emotion_model.EMOTIONS}

                # Draw bounding boxes and labels
                annotated_bgr = draw_bounding_boxes(resized_frame, faces_detail)
                # Convert BGR to RGB for Streamlit rendering
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                yield FrameResult(
                    frame_idx=current_frame_idx,
                    timestamp_sec=timestamp_sec,
                    face_count=face_count,
                    happy_pct_raw=happy_pct_raw,
                    happy_pct_smooth=happy_pct_smooth,
                    not_happy_pct=not_happy_pct,
                    annotated_frame_rgb=annotated_rgb,
                    emotion_probs_avg=emotion_probs_avg,
                    faces_detail=faces_detail,
                    progress=progress,
                    is_last=False,
                )

            current_frame_idx += 1

    finally:
        cap.release()
