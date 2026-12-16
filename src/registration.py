"""User registration workflow with multi-frame validation and biometric lifecycle."""

import base64
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import Config
from src.camera import CameraManager
from src.database import DatabaseManager
from src.face_detection import DetectedFace, FaceDetector
from src.face_encoding import FaceEncoder, embedding_to_bytes
from src.face_recognition import FaceRecognizer, cosine_similarity
from src.utils import (
    validate_department,
    validate_email,
    validate_full_name,
    validate_user_code,
)


@dataclass(frozen=True)
class RegistrationOutcome:
    """Summary returned after a successful user biometric registration."""

    user_id: int
    user_code: str
    full_name: str
    department: Optional[str]
    email: Optional[str]
    sample_count: int
    embedding_dim: int
    model_name: str


def decode_base64_frame(image_data: str) -> np.ndarray:
    """Decode a base64 or data-URL JPEG/PNG string directly in memory to BGR."""
    if not image_data or not isinstance(image_data, str):
        raise ValueError("Image payload is required.")

    encoded = image_data.strip()
    if "," in encoded and encoded.startswith("data:image/"):
        encoded = encoded.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Decoded image payload is empty or corrupted.")
    return frame


class RegistrationService:
    """Coordinates face validation, multi-sample encoding, enrollment, and deletion."""

    def __init__(
        self,
        db: DatabaseManager,
        detector: FaceDetector,
        encoder: FaceEncoder,
        recognizer: Optional[FaceRecognizer] = None,
        required_samples: int = Config.REGISTRATION_SAMPLE_COUNT,
        min_sample_consistency: float = 0.50,
    ) -> None:
        if required_samples < 1:
            raise ValueError("required_samples must be at least 1.")
        self.db = db
        self.detector = detector
        self.encoder = encoder
        self.recognizer = recognizer
        self.required_samples = int(required_samples)
        self.min_sample_consistency = float(min_sample_consistency)

    def validate_single_face(self, frame: np.ndarray) -> tuple[DetectedFace, np.ndarray]:
        """Ensure exactly one valid face is present and return (face, embedding)."""
        faces, _ = self.detector.detect(frame)
        if not faces:
            raise ValueError(
                "No valid face detected. Improve lighting and face the camera directly."
            )
        if len(faces) > 1:
            raise ValueError(
                "Multiple faces detected. Only one person may appear during registration."
            )
        face = faces[0]
        embedding = self.encoder.encode_face(frame, face)
        return face, embedding

    def _verify_sample_consistency(self, embeddings: list[np.ndarray]) -> None:
        """Ensure captured samples represent the same face before averaging."""
        if len(embeddings) <= 1:
            return
        reference = embeddings[0]
        for idx, emb in enumerate(embeddings[1:], start=2):
            sim = cosine_similarity(reference, emb)
            if sim < self.min_sample_consistency:
                raise ValueError(
                    f"Sample #{idx} did not match sample #1 consistently "
                    f"(similarity={sim:.2f} < {self.min_sample_consistency:.2f}). "
                    "Please re-capture steady frames of the same participant."
                )

    def register_from_frames(
        self,
        user_code: str,
        full_name: str,
        frames: list[np.ndarray],
        consent_given: bool,
        department: Optional[str] = None,
        email: Optional[str] = None,
    ) -> RegistrationOutcome:
        """Validate participant details + multiple frames and store only the averaged embedding."""
        if not consent_given:
            raise ValueError(
                "Informed consent from the participant is required before registration."
            )

        clean_code = validate_user_code(user_code)
        clean_name = validate_full_name(full_name)
        clean_dept = validate_department(department)
        clean_email = validate_email(email)

        if self.db.get_user_by_code(clean_code) is not None:
            raise ValueError(f"User ID '{clean_code}' is already registered.")

        if not frames or len(frames) < self.required_samples:
            raise ValueError(
                f"At least {self.required_samples} valid face frames are required "
                f"(received {len(frames) if frames else 0})."
            )

        embeddings: list[np.ndarray] = []
        for idx, frame in enumerate(frames[: self.required_samples], start=1):
            try:
                _, emb = self.validate_single_face(frame)
            except ValueError as exc:
                raise ValueError(f"Frame #{idx}: {exc}") from exc
            embeddings.append(emb)

        self._verify_sample_consistency(embeddings)
        averaged = self.encoder.average_embeddings(embeddings)
        embedding_bytes = embedding_to_bytes(averaged)

        user_id = self.db.create_user_with_embedding(
            user_code=clean_code,
            full_name=clean_name,
            department=clean_dept,
            email=clean_email,
            consent_given=True,
            embedding_bytes=embedding_bytes,
            embedding_dim=self.encoder.embedding_dim,
            model_name=self.encoder.model_name,
            sample_count=len(embeddings),
        )

        # Immediately synchronize the recognition gallery so the user is recognized live
        if self.recognizer is not None:
            self.recognizer.reload_from_db(self.db)

        return RegistrationOutcome(
            user_id=user_id,
            user_code=clean_code,
            full_name=clean_name,
            department=clean_dept,
            email=clean_email,
            sample_count=len(embeddings),
            embedding_dim=self.encoder.embedding_dim,
            model_name=self.encoder.model_name,
        )

    def register_from_camera(
        self,
        camera: CameraManager,
        user_code: str,
        full_name: str,
        consent_given: bool,
        department: Optional[str] = None,
        email: Optional[str] = None,
        max_attempts: int = 20,
    ) -> RegistrationOutcome:
        """Capture valid single-face frames from a live CameraManager and register."""
        if not consent_given:
            raise ValueError(
                "Informed consent from the participant is required before registration."
            )

        collected_frames: list[np.ndarray] = []
        attempts = 0
        while len(collected_frames) < self.required_samples and attempts < max_attempts:
            attempts += 1
            frame = camera.read_frame()
            faces, _ = self.detector.detect(frame)
            if len(faces) == 1:
                collected_frames.append(frame)

        if len(collected_frames) < self.required_samples:
            raise ValueError(
                f"Captured only {len(collected_frames)}/{self.required_samples} valid single-face "
                f"frames after {max_attempts} attempts."
            )

        return self.register_from_frames(
            user_code=user_code,
            full_name=full_name,
            frames=collected_frames,
            consent_given=consent_given,
            department=department,
            email=email,
        )

    def delete_user(self, user_code: str) -> bool:
        """Authorize-delete a user and purge their biometric embedding from DB and RAM."""
        clean_code = validate_user_code(user_code)
        deleted = self.db.delete_user_by_code(clean_code)
        if deleted and self.recognizer is not None:
            self.recognizer.reload_from_db(self.db)
        return deleted
