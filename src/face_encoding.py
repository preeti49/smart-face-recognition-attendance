"""Face cropping, landmark alignment, preprocessing, and ArcFace embedding extraction."""

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from insightface.utils import face_align

from config import Config
from models.model_config import get_face_analysis
from src.face_detection import DetectedFace


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a 1D embedding vector to unit L2 length (||v||_2 = 1)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Embedding vector has zero norm and cannot be normalized.")
    return (arr / norm).astype(np.float32)


def align_face(
    frame: np.ndarray,
    face: DetectedFace,
    output_size: int = 112,
) -> np.ndarray:
    """Crop and align a detected face into a canonical 112x112 BGR image.

    When 5-point facial landmarks (eyes, nose, mouth corners) are available,
    applies a similarity transform (rotation + scale + translation) via
    InsightFace's ArcFace template so eye/mouth positions align consistently
    before CNN feature extraction. Falls back to bounding-box resize when
    landmarks are absent.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty image array.")

    if face.landmarks is not None and face.landmarks.shape == (5, 2):
        return face_align.norm_crop(
            frame, landmark=face.landmarks, image_size=output_size, mode="arcface"
        )

    x1, y1, x2, y2 = face.bbox
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Face bounding box produced an empty crop.")
    return cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Serialize a normalized float32 embedding vector into raw bytes for SQLite BLOB."""
    normalized = l2_normalize(embedding)
    return normalized.astype(np.float32).tobytes()


def bytes_to_embedding(raw_bytes: bytes, expected_dim: int = 512) -> np.ndarray:
    """Deserialize and validate a stored SQLite BLOB embedding vector."""
    if not raw_bytes:
        raise ValueError("Stored embedding payload is empty.")
    vec = np.frombuffer(raw_bytes, dtype=np.float32)
    if vec.size != expected_dim:
        raise ValueError(
            f"Expected {expected_dim}-D embedding, got {vec.size}-D payload."
        )
    return l2_normalize(vec)


class FaceEncoder:
    """Extracts 512-D L2-normalized ArcFace embeddings from aligned face crops."""

    def __init__(
        self,
        model_pack: str = Config.MODEL_PACK_NAME,
        models_dir: Path | str = Config.MODELS_DIR,
        det_thresh: float = Config.DETECTION_CONFIDENCE_THRESHOLD,
        det_size: tuple[int, int] = Config.DETECTION_INPUT_SIZE,
        recognition_backend: Optional[Any] = None,
    ) -> None:
        self.model_pack = model_pack
        if recognition_backend is not None:
            self._rec_model = recognition_backend
        else:
            app = get_face_analysis(
                model_pack=model_pack,
                models_dir=models_dir,
                det_thresh=det_thresh,
                det_size=det_size,
            )
            self._rec_model = app.models["recognition"]

        input_size = getattr(self._rec_model, "input_size", (112, 112))
        self.input_size = int(input_size[0])
        output_shape = getattr(self._rec_model, "output_shape", [1, 512])
        self.embedding_dim = int(output_shape[-1])
        self.model_name = f"{self.model_pack}:arcface"

    def encode_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        """Run ArcFace ONNX inference on a pre-aligned 112x112 BGR face image."""
        if (
            aligned_face is None
            or not isinstance(aligned_face, np.ndarray)
            or aligned_face.shape[:2] != (self.input_size, self.input_size)
        ):
            raise ValueError(
                f"Aligned face must have spatial dimensions ({self.input_size}, {self.input_size})."
            )
        raw_embedding = self._rec_model.get_feat(aligned_face).flatten()
        return l2_normalize(raw_embedding)

    def encode_face(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align a detected face from a BGR frame and return its L2-normalized embedding."""
        aligned = align_face(frame, face, output_size=self.input_size)
        return self.encode_aligned(aligned)

    @staticmethod
    def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
        """Compute the L2-normalized centroid of multiple face sample embeddings.

        Averaging multiple validated captures reduces single-frame noise from
        minor expression, blur, or lighting variations during enrollment.
        """
        if not embeddings:
            raise ValueError("At least one embedding is required to build a template.")
        normalized = [l2_normalize(emb) for emb in embeddings]
        stacked = np.vstack(normalized)
        mean_vec = np.mean(stacked, axis=0)
        return l2_normalize(mean_vec)
