"""Vectorized cosine-similarity face recognition and strict UNKNOWN handling."""

import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from config import Config
from src.database import DatabaseManager
from src.face_detection import DetectedFace, FaceDetector
from src.face_encoding import FaceEncoder, bytes_to_embedding, l2_normalize


@dataclass(frozen=True)
class RecognitionResult:
    """Identity decision for a single detected face."""

    matched: bool
    label: str
    user_id: Optional[int]
    user_code: Optional[str]
    full_name: Optional[str]
    department: Optional[str]
    similarity: float
    threshold: float


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two embeddings."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.shape != b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.shape} vs {b.shape}.")
    score = float(np.dot(a, b))
    return max(-1.0, min(1.0, score))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute Euclidean (L2) distance between two L2-normalized embeddings."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.shape != b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.shape} vs {b.shape}.")
    return float(np.linalg.norm(a - b))


class FaceRecognizer:
    """Matches probe face embeddings against enrolled templates using cosine similarity."""

    def __init__(
        self,
        similarity_threshold: float = Config.RECOGNITION_SIMILARITY_THRESHOLD,
        embedding_dim: int = 512,
    ) -> None:
        self.embedding_dim = int(embedding_dim)
        self.similarity_threshold = self._validate_threshold(similarity_threshold)
        self._gallery_meta: list[dict[str, Any]] = []
        self._gallery_matrix: Optional[np.ndarray] = None

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        value = float(threshold)
        if not (0.0 < value <= 1.0):
            raise ValueError("Recognition similarity threshold must be in (0.0, 1.0].")
        return value

    def set_threshold(self, threshold: float) -> None:
        """Update the recognition cosine-similarity threshold at runtime."""
        self.similarity_threshold = self._validate_threshold(threshold)

    @property
    def enrolled_count(self) -> int:
        """Number of registered identities currently loaded in memory."""
        return len(self._gallery_meta)

    def load_gallery(self, records: list[dict[str, Any]]) -> int:
        """Load enrolled user embeddings into a contiguous (N, D) float32 matrix."""
        if not records:
            self._gallery_meta = []
            self._gallery_matrix = None
            return 0

        meta_list: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []

        for row in records:
            dim = int(row.get("embedding_dim", self.embedding_dim))
            vec = bytes_to_embedding(row["embedding"], expected_dim=dim)
            if vec.size != self.embedding_dim:
                raise ValueError(
                    f"Gallery embedding dimension {vec.size} does not match {self.embedding_dim}."
                )
            vectors.append(vec)
            meta_list.append(
                {
                    "user_id": int(row["user_id"]),
                    "user_code": str(row["user_code"]),
                    "full_name": str(row["full_name"]),
                    "department": row.get("department"),
                }
            )

        self._gallery_meta = meta_list
        self._gallery_matrix = np.vstack(vectors).astype(np.float32)
        return len(self._gallery_meta)

    def reload_from_db(self, db: DatabaseManager) -> int:
        """Refresh the in-memory gallery directly from SQLite."""
        return self.load_gallery(db.get_all_embeddings())

    def identify(self, probe_embedding: np.ndarray) -> RecognitionResult:
        """Identify a probe embedding or strictly return UNKNOWN if below threshold.

        Because both gallery rows and the probe vector are L2-normalized,
        matrix multiplication (gallery @ probe) computes cosine similarity
        across all N registered users in a single vectorized operation.
        """
        probe = l2_normalize(probe_embedding)
        if probe.size != self.embedding_dim:
            raise ValueError(
                f"Expected {self.embedding_dim}-D probe embedding, got {probe.size}-D."
            )

        if self._gallery_matrix is None or not self._gallery_meta:
            return RecognitionResult(
                matched=False,
                label="UNKNOWN",
                user_id=None,
                user_code=None,
                full_name=None,
                department=None,
                similarity=0.0,
                threshold=self.similarity_threshold,
            )

        similarities = np.clip(self._gallery_matrix @ probe, -1.0, 1.0)
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        # Fail closed: never assign a registered identity below threshold
        if best_score < self.similarity_threshold:
            return RecognitionResult(
                matched=False,
                label="UNKNOWN",
                user_id=None,
                user_code=None,
                full_name=None,
                department=None,
                similarity=round(best_score, 4),
                threshold=self.similarity_threshold,
            )

        person = self._gallery_meta[best_idx]
        return RecognitionResult(
            matched=True,
            label=f"{person['full_name']} ({person['user_code']})",
            user_id=person["user_id"],
            user_code=person["user_code"],
            full_name=person["full_name"],
            department=person["department"],
            similarity=round(best_score, 4),
            threshold=self.similarity_threshold,
        )

    def recognize_frame(
        self,
        frame: np.ndarray,
        detector: FaceDetector,
        encoder: FaceEncoder,
    ) -> tuple[list[tuple[DetectedFace, RecognitionResult]], dict[str, Any]]:
        """Run end-to-end detection, alignment, encoding, and matching on one frame."""
        start = time.perf_counter()
        faces, detect_meta = detector.detect(frame)

        results: list[tuple[DetectedFace, RecognitionResult]] = []
        for face in faces:
            embedding = encoder.encode_face(frame, face)
            decision = self.identify(embedding)
            results.append((face, decision))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metadata = {
            **detect_meta,
            "recognized_count": sum(1 for _, r in results if r.matched),
            "unknown_count": sum(1 for _, r in results if not r.matched),
            "processing_time_ms": round(elapsed_ms, 2),
        }
        return results, metadata
