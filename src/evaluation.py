"""Evaluation metrics and frame-latency benchmarking for face detection & recognition.

Supports:
1. Computing Precision, Recall, FAR, FRR, and per-frame latency over labeled probes.
2. Evaluating a separate consent-based test dataset directory (distinguishing
   detection rate from recognition accuracy across lighting and angle conditions).
3. Benchmarking real CPU processing time per frame using the loaded ONNX models.

Run from project root:
    python -m src.evaluation --benchmark
    python -m src.evaluation --dataset path/to/consent_test_dataset --threshold 0.45
"""

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import Config
from src.face_detection import FaceDetector
from src.face_encoding import FaceEncoder, embedding_to_bytes
from src.face_recognition import FaceRecognizer


@dataclass(frozen=True)
class EvaluationMetrics:
    """Recognition evaluation metrics computed at a specific similarity threshold."""

    threshold: float
    total_probes: int
    genuine_probes: int
    impostor_probes: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    far: float  # False Acceptance Rate = impostor false accepts / total impostor probes
    frr: float  # False Rejection Rate = genuine false rejections / total genuine probes
    avg_match_time_ms: float


def compute_recognition_metrics(
    recognizer: FaceRecognizer,
    probes: list[tuple[np.ndarray, Optional[str]]],
) -> EvaluationMetrics:
    """Evaluate recognition Precision, Recall, FAR, FRR, and matching latency.

    Args:
        recognizer: Loaded FaceRecognizer with enrolled gallery embeddings.
        probes: Sequence of (probe_embedding, expected_user_code). Use None for
            unregistered impostor probes that must be rejected as UNKNOWN.
    """
    if not probes:
        raise ValueError("At least one labeled probe embedding is required.")

    tp = fp = fn = tn = 0
    impostor_false_accepts = 0
    genuine_total = 0
    impostor_total = 0

    start = time.perf_counter()
    for embedding, expected_code in probes:
        result = recognizer.identify(embedding)
        if expected_code is None:
            impostor_total += 1
            if result.matched:
                fp += 1
                impostor_false_accepts += 1
            else:
                tn += 1
        else:
            genuine_total += 1
            if result.matched and result.user_code == expected_code:
                tp += 1
            elif result.matched and result.user_code != expected_code:
                # Wrong identity match is both a false positive acceptance and a false rejection
                fp += 1
                fn += 1
            else:
                fn += 1
    total_ms = (time.perf_counter() - start) * 1000.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = impostor_false_accepts / impostor_total if impostor_total > 0 else 0.0
    frr = fn / genuine_total if genuine_total > 0 else 0.0

    return EvaluationMetrics(
        threshold=recognizer.similarity_threshold,
        total_probes=len(probes),
        genuine_probes=genuine_total,
        impostor_probes=impostor_total,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        far=round(far, 4),
        frr=round(frr, 4),
        avg_match_time_ms=round(total_ms / len(probes), 4),
    )


def benchmark_pipeline_latency(
    detector: FaceDetector,
    encoder: FaceEncoder,
    recognizer: FaceRecognizer,
    frames: list[np.ndarray],
) -> dict[str, float]:
    """Measure end-to-end per-frame detection + encoding + matching time on CPU."""
    if not frames:
        raise ValueError("At least one frame is required for benchmarking.")

    timings_ms: list[float] = []
    # Warm-up run so initial ONNX Runtime buffer allocation does not skew stats
    recognizer.recognize_frame(frames[0], detector, encoder)

    for frame in frames:
        _, meta = recognizer.recognize_frame(frame, detector, encoder)
        timings_ms.append(float(meta["processing_time_ms"]))

    mean_ms = float(np.mean(timings_ms))
    return {
        "frames_tested": float(len(frames)),
        "mean_ms": round(mean_ms, 2),
        "min_ms": round(float(np.min(timings_ms)), 2),
        "max_ms": round(float(np.max(timings_ms)), 2),
        "estimated_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def evaluate_dataset_directory(
    dataset_dir: Path,
    threshold: float = Config.RECOGNITION_SIMILARITY_THRESHOLD,
) -> dict[str, object]:
    """Evaluate detection rate and recognition metrics on a consent-based test dataset.

    Expected directory layout:
        dataset_dir/
          enrolled/<USER_CODE>__<Full_Name>/*.jpg|png
          probes/<USER_CODE>/*.jpg|png
          probes/UNKNOWN/*.jpg|png
    """
    enrolled_dir = dataset_dir / "enrolled"
    probes_dir = dataset_dir / "probes"
    if not enrolled_dir.is_dir() or not probes_dir.is_dir():
        raise ValueError(
            "Dataset directory must contain 'enrolled/' and 'probes/' subdirectories."
        )

    detector = FaceDetector()
    encoder = FaceEncoder()
    recognizer = FaceRecognizer(similarity_threshold=threshold, embedding_dim=encoder.embedding_dim)

    gallery_records = []
    for idx, person_dir in enumerate(sorted(enrolled_dir.iterdir()), start=1):
        if not person_dir.is_dir():
            continue
        parts = person_dir.name.split("__", 1)
        user_code = parts[0].upper()
        full_name = parts[1].replace("_", " ") if len(parts) > 1 else user_code

        sample_embeddings = []
        for img_path in sorted(person_dir.iterdir()):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            faces, _ = detector.detect(img)
            if len(faces) == 1:
                sample_embeddings.append(encoder.encode_face(img, faces[0]))

        if sample_embeddings:
            avg = encoder.average_embeddings(sample_embeddings)
            gallery_records.append(
                {
                    "user_id": idx,
                    "user_code": user_code,
                    "full_name": full_name,
                    "department": None,
                    "embedding": embedding_to_bytes(avg),
                    "embedding_dim": encoder.embedding_dim,
                }
            )

    recognizer.load_gallery(gallery_records)

    total_probe_images = 0
    detected_single_face_images = 0
    labeled_probes: list[tuple[np.ndarray, Optional[str]]] = []
    frame_times_ms: list[float] = []

    for label_dir in sorted(probes_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        expected_code = None if label_dir.name.upper() == "UNKNOWN" else label_dir.name.upper()
        for img_path in sorted(label_dir.iterdir()):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            total_probe_images += 1
            t0 = time.perf_counter()
            faces, _ = detector.detect(img)
            if faces:
                detected_single_face_images += 1
                emb = encoder.encode_face(img, faces[0])
                labeled_probes.append((emb, expected_code))
            frame_times_ms.append((time.perf_counter() - t0) * 1000.0)

    metrics = compute_recognition_metrics(recognizer, labeled_probes)
    detection_rate = (
        round(detected_single_face_images / total_probe_images, 4)
        if total_probe_images > 0
        else 0.0
    )

    return {
        "enrolled_identities": len(gallery_records),
        "total_probe_images": total_probe_images,
        "faces_detected": detected_single_face_images,
        "detection_rate": detection_rate,
        "avg_detection_and_encoding_ms": round(float(np.mean(frame_times_ms)), 2)
        if frame_times_ms
        else 0.0,
        "recognition_metrics": asdict(metrics),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Face Recognition & Latency")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark CPU frame latency")
    parser.add_argument("--dataset", type=Path, help="Path to consent-based evaluation dataset")
    parser.add_argument(
        "--threshold",
        type=float,
        default=Config.RECOGNITION_SIMILARITY_THRESHOLD,
        help="Cosine similarity threshold",
    )
    args = parser.parse_args()

    if args.dataset:
        report = evaluate_dataset_directory(args.dataset, threshold=args.threshold)
        print(report)
        return

    # Default or --benchmark: measure real SCRFD + ArcFace CPU inference speed
    detector = FaceDetector()
    encoder = FaceEncoder()
    recognizer = FaceRecognizer(similarity_threshold=args.threshold, embedding_dim=encoder.embedding_dim)
    rng = np.random.default_rng(42)
    synthetic_frames = [
        rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8) for _ in range(10)
    ]
    stats = benchmark_pipeline_latency(detector, encoder, recognizer, synthetic_frames)
    print("CPU Pipeline Latency Benchmark (640x480 frames):", stats)


if __name__ == "__main__":
    _main()
