"""Automated tests for Precision, Recall, FAR, FRR, and latency benchmarking."""

import numpy as np
import pytest

from src.evaluation import benchmark_pipeline_latency, compute_recognition_metrics
from src.face_detection import FaceDetector
from src.face_encoding import FaceEncoder, embedding_to_bytes, l2_normalize
from src.face_recognition import FaceRecognizer


def _basis(idx: int, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _noisy_probe(base_idx: int, sim: float, noise_idx: int = 100) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[base_idx] = sim
    v[noise_idx] = float(np.sqrt(max(0.0, 1.0 - sim ** 2)))
    return l2_normalize(v)


def test_compute_recognition_metrics_precision_recall_far_frr() -> None:
    recognizer = FaceRecognizer(similarity_threshold=0.50, embedding_dim=512)
    recognizer.load_gallery(
        [
            {
                "user_id": 1,
                "user_code": "U01",
                "full_name": "User One",
                "department": "CSE",
                "embedding": embedding_to_bytes(_basis(0)),
                "embedding_dim": 512,
            },
            {
                "user_id": 2,
                "user_code": "U02",
                "full_name": "User Two",
                "department": "IT",
                "embedding": embedding_to_bytes(_basis(1)),
                "embedding_dim": 512,
            },
        ]
    )

    probes = [
        (_noisy_probe(0, 0.85), "U01"),  # TP
        (_noisy_probe(1, 0.72), "U02"),  # TP
        (_noisy_probe(0, 0.40), "U01"),  # FN (false rejection)
        (_noisy_probe(5, 0.90), None),   # TN (impostor orthogonal -> rejected)
        (_noisy_probe(0, 0.65), None),   # FP (impostor falsely accepted as U01)
    ]

    m = compute_recognition_metrics(recognizer, probes)
    assert m.true_positives == 2
    assert m.false_negatives == 1
    assert m.true_negatives == 1
    assert m.false_positives == 1
    assert m.precision == pytest.approx(2 / 3, abs=1e-4)
    assert m.recall == pytest.approx(2 / 3, abs=1e-4)
    assert m.far == pytest.approx(0.5, abs=1e-4)
    assert m.frr == pytest.approx(1 / 3, abs=1e-4)


def test_real_cpu_pipeline_benchmark_runs_cleanly() -> None:
    detector = FaceDetector()
    encoder = FaceEncoder()
    recognizer = FaceRecognizer(similarity_threshold=0.45, embedding_dim=512)

    frames = [np.full((480, 640, 3), 120, dtype=np.uint8) for _ in range(3)]
    bench = benchmark_pipeline_latency(detector, encoder, recognizer, frames)
    assert bench["frames_tested"] == 3.0
    assert bench["mean_ms"] > 0.0
    assert bench["estimated_fps"] > 0.0
