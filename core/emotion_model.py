"""Facial emotion recognition model using lightweight FER+ ONNX."""

from typing import Dict, Tuple
import cv2
import numpy as np
import onnxruntime as ort


class EmotionModel:
    """Predicts discrete facial emotions using the FER+ ONNX model.

    The model outputs softmax probabilities over 8 canonical emotion classes:
    neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.

    Phase 2 ready: full emotion probability distributions are returned on every call.
    """

    EMOTIONS: Tuple[str, ...] = (
        "neutral",
        "happiness",
        "surprise",
        "sadness",
        "anger",
        "disgust",
        "fear",
        "contempt",
    )

    def __init__(self, model_path: str) -> None:
        """Initialize ONNX runtime session on CPU.

        Args:
            model_path: Path to emotion-ferplus-8.onnx.
        """
        # Strictly CPU execution provider for portability and low resource usage
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, face_crop: np.ndarray) -> np.ndarray:
        """Preprocess face crop into FER+ expected input tensor (1, 1, 64, 64).

        Args:
            face_crop: BGR face image crop.

        Returns:
            Float32 tensor of shape (1, 1, 64, 64) with pixel values [0, 255].
        """
        if len(face_crop.shape) == 3 and face_crop.shape[2] == 3:
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_crop

        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_LINEAR)
        tensor = resized.astype(np.float32).reshape(1, 1, 64, 64)
        return tensor

    def predict(self, face_crop: np.ndarray) -> Dict[str, float]:
        """Predict emotion probabilities for a single cropped face.

        Args:
            face_crop: BGR numpy image array of cropped face.

        Returns:
            Dictionary mapping emotion names to softmax probability scores in [0.0, 1.0].
            Includes 'happiness' (Happy prob) along with all other 7 emotions.
        """
        if face_crop is None or face_crop.size == 0:
            return {emotion: 0.0 for emotion in self.EMOTIONS}

        tensor = self.preprocess(face_crop)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]

        # Numerically stable softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        return {
            emotion: float(prob) for emotion, prob in zip(self.EMOTIONS, probs)
        }
