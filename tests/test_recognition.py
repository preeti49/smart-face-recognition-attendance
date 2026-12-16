"""Automated tests for alignment, ArcFace encoding, similarity math, and UNKNOWN handling."""

import numpy as np
import pytest

from config import TestConfig
from src.database import DatabaseManager
from src.face_detection import DetectedFace
from src.face_encoding import (
    FaceEncoder,
    align_face,
    bytes_to_embedding,
    embedding_to_bytes,
    l2_normalize,
)
from src.face_recognition import (
    FaceRecognizer,
    cosine_similarity,
    euclidean_distance,
)


def _make_unit_vector(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    return l2_normalize(vec)


def test_similarity_and_distance_mathematics() -> None:
    v1 = _make_unit_vector(seed=10)
    v2 = _make_unit_vector(seed=20)

    assert cosine_similarity(v1, v1) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(v1, -v1) == pytest.approx(-1.0, abs=1e-6)
    assert euclidean_distance(v1, v1) == pytest.approx(0.0, abs=1e-6)
    assert euclidean_distance(v1, -v1) == pytest.approx(2.0, abs=1e-6)

    # Verify exact identity for unit vectors: ||a - b||^2 == 2 * (1 - cos(theta))
    cos_sim = cosine_similarity(v1, v2)
    euc_dist = euclidean_distance(v1, v2)
    assert euc_dist ** 2 == pytest.approx(2.0 * (1.0 - cos_sim), abs=1e-5)

    # Orthogonal vectors
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(e1, e2) == pytest.approx(0.0, abs=1e-6)
    assert euclidean_distance(e1, e2) == pytest.approx(np.sqrt(2.0), abs=1e-6)


def test_l2_normalize_rejects_invalid_vectors() -> None:
    with pytest.raises(ValueError, match="empty"):
        l2_normalize(np.array([]))
    with pytest.raises(ValueError, match="zero norm"):
        l2_normalize(np.zeros(512, dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        bad = np.ones(512, dtype=np.float32)
        bad[0] = np.nan
        l2_normalize(bad)


def test_embedding_serialization_roundtrip_and_validation() -> None:
    vec = _make_unit_vector(seed=33)
    raw = embedding_to_bytes(vec)
    restored = bytes_to_embedding(raw, expected_dim=512)
    assert restored.shape == (512,)
    assert np.allclose(vec, restored, atol=1e-6)

    with pytest.raises(ValueError, match="512-D"):
        bytes_to_embedding(raw[:64], expected_dim=512)


def test_real_arcface_encoder_outputs_unit_512d_embedding() -> None:
    encoder = FaceEncoder()
    assert encoder.embedding_dim == 512
    assert encoder.input_size == 112

    rng = np.random.default_rng(7)
    synthetic_crop = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    emb1 = encoder.encode_aligned(synthetic_crop)
    emb2 = encoder.encode_aligned(synthetic_crop)

    assert emb1.shape == (512,)
    assert emb1.dtype == np.float32
    assert np.linalg.norm(emb1) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(emb1, emb2, atol=1e-6)

    # Verify landmark alignment + encoding on a larger frame
    frame = rng.integers(0, 255, size=(240, 240, 3), dtype=np.uint8)
    landmarks = np.array(
        [[80, 90], [150, 90], [115, 125], [90, 160], [140, 160]], dtype=np.float32
    )
    face = DetectedFace(bbox=(50, 50, 180, 190), confidence=0.95, landmarks=landmarks)
    aligned = align_face(frame, face, output_size=112)
    assert aligned.shape == (112, 112, 3)
    emb_from_frame = encoder.encode_face(frame, face)
    assert emb_from_frame.shape == (512,)

    avg = FaceEncoder.average_embeddings([emb1, emb_from_frame])
    assert np.linalg.norm(avg) == pytest.approx(1.0, abs=1e-5)


def test_recognizer_unknown_handling_and_threshold_boundary() -> None:
    recognizer = FaceRecognizer(similarity_threshold=0.50, embedding_dim=512)

    # Empty gallery always returns UNKNOWN
    probe = _make_unit_vector(seed=100)
    empty_res = recognizer.identify(probe)
    assert empty_res.matched is False
    assert empty_res.label == "UNKNOWN"
    assert empty_res.user_id is None

    # Create two orthogonal basis vectors in 512-D space
    base_a = np.zeros(512, dtype=np.float32)
    base_a[0] = 1.0
    base_b = np.zeros(512, dtype=np.float32)
    base_b[1] = 1.0

    recognizer.load_gallery(
        [
            {
                "user_id": 1,
                "user_code": "CS01",
                "full_name": "Alice",
                "department": "CSE",
                "embedding": embedding_to_bytes(base_a),
                "embedding_dim": 512,
            },
            {
                "user_id": 2,
                "user_code": "CS02",
                "full_name": "Bob",
                "department": "IT",
                "embedding": embedding_to_bytes(base_b),
                "embedding_dim": 512,
            },
        ]
    )

    # Probe with cosine similarity 0.49 to Alice (strictly below 0.50 -> UNKNOWN)
    below_probe = np.zeros(512, dtype=np.float32)
    below_probe[0] = 0.49
    below_probe[2] = float(np.sqrt(1.0 - 0.49 ** 2))
    unknown_res = recognizer.identify(below_probe)
    assert unknown_res.matched is False
    assert unknown_res.label == "UNKNOWN"
    assert unknown_res.user_code is None
    assert unknown_res.similarity == pytest.approx(0.49, abs=1e-3)

    # Probe with cosine similarity 0.85 to Bob -> recognized as Bob
    bob_probe = np.zeros(512, dtype=np.float32)
    bob_probe[1] = 0.85
    bob_probe[2] = float(np.sqrt(1.0 - 0.85 ** 2))
    bob_res = recognizer.identify(bob_probe)
    assert bob_res.matched is True
    assert bob_res.user_code == "CS02"
    assert bob_res.full_name == "Bob"
    assert bob_res.label == "Bob (CS02)"
    assert bob_res.similarity == pytest.approx(0.85, abs=1e-3)


def test_recognizer_reloads_from_sqlite_database() -> None:
    db = DatabaseManager(TestConfig.DATABASE_PATH)
    db.initialize_schema()
    try:
        vec = _make_unit_vector(seed=55)
        db.create_user_with_embedding(
            user_code="CS99",
            full_name="Test Student",
            department="CSE",
            email=None,
            consent_given=True,
            embedding_bytes=embedding_to_bytes(vec),
            embedding_dim=512,
            model_name="buffalo_sc:arcface",
            sample_count=5,
        )

        recognizer = FaceRecognizer(similarity_threshold=0.45, embedding_dim=512)
        count = recognizer.reload_from_db(db)
        assert count == 1

        match = recognizer.identify(vec)
        assert match.matched is True
        assert match.user_code == "CS99"
        assert match.similarity == pytest.approx(1.0, abs=1e-4)
    finally:
        db.close()
