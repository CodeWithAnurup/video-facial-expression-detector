"""Utility functions for video processing, rotation, bounding boxes, and model downloads."""

import os
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Pre-trained model URLs with resilient fallbacks
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "min_size_bytes": 100_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    "ferplus": {
        "filename": "emotion-ferplus-8.onnx",
        "min_size_bytes": 10_000_000,
        "urls": [
            "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
            "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        ],
    },
}


def download_file(urls: List[str], target_path: Path, min_size_bytes: int) -> Path:
    """Download a file from a list of URLs with fallback and size verification.

    Args:
        urls: List of mirror URLs to try sequentially.
        target_path: Destination local file path.
        min_size_bytes: Minimum expected file size in bytes to detect corrupt/LFS stubs.

    Returns:
        Path to the downloaded file.

    Raises:
        RuntimeError: If all URLs fail or the resulting file is invalid.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if already present and valid
    if target_path.exists() and target_path.stat().st_size >= min_size_bytes:
        return target_path

    errors: List[str] = []
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
                if len(content) < min_size_bytes:
                    raise ValueError(
                        f"Downloaded content too small ({len(content)} bytes), likely a Git-LFS pointer."
                    )
                with open(target_path, "wb") as f:
                    f.write(content)

            if target_path.stat().st_size >= min_size_bytes:
                return target_path
        except Exception as exc:
            errors.append(f"{url} -> {exc}")

    raise RuntimeError(
        f"Failed to download model to {target_path}. Errors encountered:\n"
        + "\n".join(errors)
    )


def ensure_models_downloaded(models_dir: str = "models") -> Tuple[str, str]:
    """Ensure both face detection and emotion recognition ONNX models exist locally.

    Args:
        models_dir: Relative or absolute directory path to store models.

    Returns:
        Tuple of (yunet_path, ferplus_path).
    """
    base_dir = Path(models_dir)
    yunet_cfg = MODEL_CONFIGS["yunet"]
    ferplus_cfg = MODEL_CONFIGS["ferplus"]

    yunet_path = base_dir / yunet_cfg["filename"]
    ferplus_path = base_dir / ferplus_cfg["filename"]

    download_file(yunet_cfg["urls"], yunet_path, yunet_cfg["min_size_bytes"])
    download_file(ferplus_cfg["urls"], ferplus_path, ferplus_cfg["min_size_bytes"])

    return str(yunet_path), str(ferplus_path)


def get_video_metadata(video_path: str) -> Dict[str, Any]:
    """Retrieve video stream metadata including fps, total frames, and duration.

    Args:
        video_path: Path to the input video file.

    Returns:
        Dict with keys: fps, total_frames, duration_sec, width, height, rotation.

    Raises:
        ValueError: If video cannot be opened or has 0 frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        # Check orientation flag in OpenCV if available
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or np.isnan(fps):
            fps = 25.0  # Sensible default fallback if metadata missing

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rotation = float(cap.get(cv2.CAP_PROP_ORIENTATION_META))

        # Check for non-standard rotation attribute
        if np.isnan(rotation) or rotation < 0:
            rotation = 0.0

        duration_sec = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

        return {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "width": width,
            "height": height,
            "rotation": rotation,
        }
    finally:
        cap.release()


def correct_rotation(frame: np.ndarray, rotation: float) -> np.ndarray:
    """Rotate image frame based on container metadata orientation.

    Args:
        frame: BGR numpy image array.
        rotation: Rotation angle in degrees (e.g. 90, 180, 270).

    Returns:
        Rotated BGR numpy image array.
    """
    rot = int(round(rotation)) % 360
    if rot == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif rot == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def resize_frame(frame: np.ndarray, max_side: int = 960) -> Tuple[np.ndarray, float]:
    """Resize frame so its longest side does not exceed max_side, keeping aspect ratio.

    Args:
        frame: BGR numpy image array.
        max_side: Maximum allowable dimension for height or width.

    Returns:
        Tuple of (resized_frame, scale_factor).
    """
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame, 1.0

    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def crop_face(
    frame: np.ndarray, box: Tuple[int, int, int, int], margin_pct: float = 0.10
) -> Optional[np.ndarray]:
    """Crop face region from frame with an outer safety margin.

    Args:
        frame: BGR numpy image array.
        box: Tuple of (x, y, w, h).
        margin_pct: Fractional padding around the bounding box (default 10%).

    Returns:
        Cropped numpy array or None if crop bounds are empty/invalid.
    """
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return None

    img_h, img_w = frame.shape[:2]
    margin_x = int(w * margin_pct)
    margin_y = int(h * margin_pct)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(img_w, x + w + margin_x)
    y2 = min(img_h, y + h + margin_y)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def draw_bounding_boxes(frame: np.ndarray, faces: List[Dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and emotion labels on a frame copy.

    Each box is labelled 'Happy XX%' and colored green (happy >= 50%) or red (otherwise).

    Args:
        frame: BGR numpy image array.
        faces: List of dicts, each with keys 'box': (x, y, w, h) and 'happy_prob': float.

    Returns:
        Annotated BGR frame copy.
    """
    output = frame.copy()
    h, w = output.shape[:2]

    # Dynamically scale font and lines according to frame resolution
    line_thickness = max(2, int(round(min(h, w) / 300)))
    font_scale = max(0.45, min(h, w) / 800.0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for face in faces:
        bx, by, bw, bh = face["box"]
        happy_prob = float(face.get("happy_prob", 0.0))
        happy_pct = happy_prob * 100.0

        # Green if happy > 50%, Red otherwise (BGR format)
        if happy_pct > 50.0:
            box_color = (34, 197, 94)  # Modern bright emerald green
        else:
            box_color = (68, 68, 239)  # Modern bold crimson red

        # Draw main face rectangle
        cv2.rectangle(
            output,
            (bx, by),
            (bx + bw, by + bh),
            color=box_color,
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )

        # Label styling
        label = f"Happy {happy_pct:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, thickness=line_thickness
        )

        # Draw label below the box, or inside at the bottom if overflowing frame height
        if by + bh + text_h + 10 > h:
            rect_pt1 = (bx, by + bh - text_h - 10)
            rect_pt2 = (bx + text_w + 8, by + bh)
            text_origin = (bx + 4, by + bh - 7)
        else:
            rect_pt1 = (bx, by + bh)
            rect_pt2 = (bx + text_w + 8, by + bh + text_h + 10)
            text_origin = (bx + 4, by + bh + text_h + 3)

        cv2.rectangle(
            output,
            rect_pt1,
            rect_pt2,
            color=box_color,
            thickness=-1,
        )

        # Text in white
        cv2.putText(
            output,
            label,
            text_origin,
            font,
            font_scale,
            color=(255, 255, 255),
            thickness=max(1, line_thickness - 1),
            lineType=cv2.LINE_AA,
        )

    return output
