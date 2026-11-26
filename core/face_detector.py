"""OpenCV YuNet face detector wrapper."""

from typing import List, Tuple
import cv2
import numpy as np


class FaceDetector:
    """Detects human faces using OpenCV's lightweight YuNet ONNX model.

    Args:
        model_path: Path to the face_detection_yunet_2023mar.onnx weights.
        conf_threshold: Minimum confidence score to retain a detection (default: 0.7).
        min_face_size: Minimum width and height in pixels to retain a face (default: 40).
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.7,
        min_face_size: int = 40,
    ) -> None:
        self.conf_threshold: float = conf_threshold
        self.min_face_size: int = min_face_size
        self._input_size: Tuple[int, int] = (320, 320)

        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=self._input_size,
            score_threshold=self.conf_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )

    def set_conf_threshold(self, threshold: float) -> None:
        """Update detection confidence score threshold."""
        self.conf_threshold = threshold
        self.detector.setScoreThreshold(threshold)

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Detect faces in a given BGR frame.

        Args:
            frame: Input BGR image array.

        Returns:
            List of detected faces as (x, y, w, h, score).
            Only faces with score >= conf_threshold and dimensions >= min_face_size
            are included, clamped to the frame dimensions.
        """
        h, w = frame.shape[:2]
        if (w, h) != self._input_size:
            self._input_size = (w, h)
            self.detector.setInputSize((w, h))

        _, raw_faces = self.detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: List[Tuple[int, int, int, int, float]] = []
        for face in raw_faces:
            score = float(face[-1])
            if score < self.conf_threshold:
                continue

            bx = int(round(face[0]))
            by = int(round(face[1]))
            bw = int(round(face[2]))
            bh = int(round(face[3]))

            # Ignore faces smaller than min_face_size
            if bw < self.min_face_size or bh < self.min_face_size:
                continue

            # Clamp bounding box coordinates to image boundaries
            x1 = max(0, min(bx, w - 1))
            y1 = max(0, min(by, h - 1))
            w_clamped = max(0, min(bw, w - x1))
            h_clamped = max(0, min(bh, h - y1))

            if w_clamped < self.min_face_size or h_clamped < self.min_face_size:
                continue

            results.append((x1, y1, w_clamped, h_clamped, score))

        return results
