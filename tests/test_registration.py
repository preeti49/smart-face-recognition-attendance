"""Automated tests for multi-frame user registration, consent, and deletion."""

import base64
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from config import TestConfig
from src.database import DatabaseManager
from src.face_detection import DetectedFace, FaceDetector
from src.face_encoding import FaceEncoder, l2_normalize
from src.face_recognition import FaceRecognizer
from src.registration import RegistrationService, decode_base64_frame


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.normal(size=512).astype(np.float32))


class _StubDetector(FaceDetector):
    """Test double controlling detected face count based on pixel tag in frame[0, 0, 0]."""

    def __init__(self) -> None:
        self.confidence_threshold = 0.60
        self.min_face_size_px = 60
        self.low_light_threshold = 75.0

    def detect(self, frame: np.ndarray):
        tag = int(frame[0, 0, 0])
        if tag == 0:
            return [], {"low_light_enhanced": False, "raw_detections": 0, "face_count": 0}
        if tag == 2:
            f1 = DetectedFace(bbox=(10, 10, 100, 100), confidence=0.9, landmarks=None)
            f2 = DetectedFace(bbox=(120, 10, 210, 100), confidence=0.9, landmarks=None)
            return [f1, f2], {"low_light_enhanced": False, "raw_detections": 2, "face_count": 2}
        f = DetectedFace(bbox=(20, 20, 140, 140), confidence=0.95, landmarks=None)
        return [f], {"low_light_enhanced": False, "raw_detections": 1, "face_count": 1}


class _StubEncoder(FaceEncoder):
    """Test double mapping frame[0, 0, 1] seed tag to deterministic 512-D embeddings."""

    def __init__(self) -> None:
        self.model_pack = "stub"
        self.input_size = 112
        self.embedding_dim = 512
        self.model_name = "stub:arcface"

    def encode_face(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        seed = int(frame[0, 0, 1])
        return _unit_vec(seed)


def _tagged_frame(face_count_tag: int = 1, identity_seed: int = 42) -> np.ndarray:
    frame = np.full((200, 200, 3), 120, dtype=np.uint8)
    frame[0, 0, 0] = face_count_tag
    frame[0, 0, 1] = identity_seed
    return frame


@pytest.fixture()
def reg_env():
    db = DatabaseManager(TestConfig.DATABASE_PATH)
    db.initialize_schema()
    detector = _StubDetector()
    encoder = _StubEncoder()
    recognizer = FaceRecognizer(similarity_threshold=0.45, embedding_dim=512)
    service = RegistrationService(
        db=db,
        detector=detector,
        encoder=encoder,
        recognizer=recognizer,
        required_samples=5,
        min_sample_consistency=0.50,
    )
    yield db, recognizer, service
    db.close()


def test_registration_success_updates_db_and_recognizer_without_saving_images(
    reg_env, tmp_path, monkeypatch
) -> None:
    db, recognizer, service = reg_env
    monkeypatch.chdir(tmp_path)

    frames = [_tagged_frame(1, identity_seed=11) for _ in range(5)]
    outcome = service.register_from_frames(
        user_code="cs2025010",
        full_name="Diya Kulkarni",
        frames=frames,
        consent_given=True,
        department="CSE",
        email="diya@example.com",
    )

    assert outcome.user_code == "CS2025010"
    assert outcome.sample_count == 5
    assert recognizer.enrolled_count == 1

    # Zero raw images saved on disk
    assert list(tmp_path.glob("*.jpg")) == []
    assert list(tmp_path.glob("*.png")) == []

    # Newly registered person is immediately recognizable
    probe = _unit_vec(11)
    result = recognizer.identify(probe)
    assert result.matched is True
    assert result.user_code == "CS2025010"

    # Deleting user wipes DB and removes them from recognizer
    assert service.delete_user("CS2025010") is True
    assert db.count_users() == 0
    assert recognizer.enrolled_count == 0
    assert recognizer.identify(probe).matched is False


def test_registration_rejects_missing_consent_bad_frames_and_duplicates(reg_env) -> None:
    _, _, service = reg_env
    valid_frames = [_tagged_frame(1, 21) for _ in range(5)]

    with pytest.raises(ValueError, match="consent"):
        service.register_from_frames("CS01", "Test User", valid_frames, consent_given=False)

    # Fewer frames than required
    with pytest.raises(ValueError, match="5 valid face frames"):
        service.register_from_frames("CS01", "Test User", valid_frames[:2], consent_given=True)

    # Frame with no face
    no_face_frames = [_tagged_frame(1, 21) for _ in range(4)] + [_tagged_frame(0, 21)]
    with pytest.raises(ValueError, match="No valid face detected"):
        service.register_from_frames("CS01", "Test User", no_face_frames, consent_given=True)

    # Frame with multiple faces
    multi_face_frames = [_tagged_frame(1, 21) for _ in range(4)] + [_tagged_frame(2, 21)]
    with pytest.raises(ValueError, match="Multiple faces detected"):
        service.register_from_frames("CS01", "Test User", multi_face_frames, consent_given=True)

    # Inconsistent samples (different identity mid-capture)
    mixed_frames = [_tagged_frame(1, 21) for _ in range(4)] + [_tagged_frame(1, 99)]
    with pytest.raises(ValueError, match="consistently"):
        service.register_from_frames("CS01", "Test User", mixed_frames, consent_given=True)

    # Duplicate user_code rejection
    service.register_from_frames("CS01", "Test User", valid_frames, consent_given=True)
    with pytest.raises(ValueError, match="already registered"):
        service.register_from_frames("CS01", "Another User", valid_frames, consent_given=True)


def test_register_from_camera_skips_blank_frames_and_collects_valid_samples(reg_env) -> None:
    _, recognizer, service = reg_env
    mock_cam = MagicMock()
    # Two empty frames followed by five valid single-face frames
    mock_cam.read_frame.side_effect = [
        _tagged_frame(0, 31),
        _tagged_frame(2, 31),
        *[_tagged_frame(1, 31) for _ in range(5)],
    ]

    outcome = service.register_from_camera(
        camera=mock_cam,
        user_code="EC2025001",
        full_name="Arjun Mehta",
        consent_given=True,
        department="ECE",
        max_attempts=10,
    )
    assert outcome.user_code == "EC2025001"
    assert recognizer.enrolled_count == 1


def test_decode_base64_frame_roundtrip_and_validation() -> None:
    img = np.full((64, 64, 3), 90, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64_str = base64.b64encode(buf.tobytes()).decode("ascii")
    data_url = f"data:image/jpeg;base64,{b64_str}"

    decoded = decode_base64_frame(data_url)
    assert decoded.shape == (64, 64, 3)

    with pytest.raises(ValueError):
        decode_base64_frame("not-valid-base64!!!")
