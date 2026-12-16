"""Multi-face detection, low-light CLAHE enhancement, and frame annotation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from config import Config
from models.model_config import get_face_analysis


@dataclass(frozen=True)
class DetectedFace:
    """Structured face detection output containing bounding box, score, and landmarks."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    landmarks: Optional[np.ndarray]  # shape (5, 2): eyes, nose, mouth corners

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def enhance_low_light(
    frame: np.ndarray, luma_threshold: float = Config.LOW_LIGHT_LUMA_THRESHOLD
) -> tuple[np.ndarray, bool]:
    """Improve contrast in dark frames using CLAHE on the LAB lightness channel.

    Applying CLAHE only to the L channel preserves relative color balance
    while making facial edges clearer for the detector in dim lighting.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        raise ValueError("Expected a valid 3-channel BGR image.")

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    mean_luma = float(np.mean(l_channel))

    if mean_luma >= luma_threshold:
        return frame, False

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True


class FaceDetector:
    """Detects multiple faces and 5-point facial landmarks using SCRFD (InsightFace)."""

    def __init__(
        self,
        model_pack: str = Config.MODEL_PACK_NAME,
        models_dir: Path | str = Config.MODELS_DIR,
        confidence_threshold: float = Config.DETECTION_CONFIDENCE_THRESHOLD,
        min_face_size_px: int = Config.MIN_FACE_SIZE_PX,
        det_size: tuple[int, int] = Config.DETECTION_INPUT_SIZE,
        low_light_threshold: float = Config.LOW_LIGHT_LUMA_THRESHOLD,
        detector_backend: Optional[Any] = None,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.min_face_size_px = int(min_face_size_px)
        self.low_light_threshold = float(low_light_threshold)

        if detector_backend is not None:
            self._det_model = detector_backend
        else:
            app = get_face_analysis(
                model_pack=model_pack,
                models_dir=models_dir,
                det_thresh=self.confidence_threshold,
                det_size=det_size,
            )
            self._det_model = app.det_model

    def detect(self, frame: np.ndarray) -> tuple[list[DetectedFace], dict[str, Any]]:
        """Detect all valid faces in a BGR frame.

        Returns:
            A tuple of (detected_faces_sorted_by_area_desc, metadata_dict).
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy image array.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input frame must be a 3-channel BGR image.")

        frame_h, frame_w = frame.shape[:2]
        processed_frame, low_light_enhanced = enhance_low_light(
            frame, luma_threshold=self.low_light_threshold
        )

        bboxes, kpss = self._det_model.detect(
            processed_frame, max_num=0, metric="default"
        )

        faces: list[DetectedFace] = []
        raw_count = 0 if bboxes is None else int(bboxes.shape[0])

        if bboxes is not None and raw_count > 0:
            for idx in range(raw_count):
                x1, y1, x2, y2, score = bboxes[idx, :5]
                confidence = float(score)
                if confidence < self.confidence_threshold:
                    continue

                # Clip bounding box coordinates safely within frame boundaries
                cx1 = max(0, min(frame_w - 1, int(round(x1))))
                cy1 = max(0, min(frame_h - 1, int(round(y1))))
                cx2 = max(0, min(frame_w, int(round(x2))))
                cy2 = max(0, min(frame_h, int(round(y2))))

                if (cx2 - cx1) < self.min_face_size_px or (cy2 - cy1) < self.min_face_size_px:
                    continue

                landmarks = None
                if kpss is not None and idx < len(kpss):
                    landmarks = np.asarray(kpss[idx], dtype=np.float32)

                faces.append(
                    DetectedFace(
                        bbox=(cx1, cy1, cx2, cy2),
                        confidence=confidence,
                        landmarks=landmarks,
                    )
                )

        faces.sort(key=lambda f: f.area, reverse=True)
        metadata = {
            "low_light_enhanced": low_light_enhanced,
            "raw_detections": raw_count,
            "face_count": len(faces),
        }
        return faces, metadata

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        faces: list[DetectedFace],
        labels: Optional[list[str]] = None,
        colors: Optional[list[tuple[int, int, int]]] = None,
        low_light_enhanced: bool = False,
    ) -> np.ndarray:
        """Draw bounding boxes, identity/confidence labels, and status banners."""
        annotated = frame.copy()
        frame_h, frame_w = annotated.shape[:2]

        if low_light_enhanced:
            cv2.putText(
                annotated,
                "Low-light CLAHE active",
                (12, frame_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 80),
                1,
                cv2.LINE_AA,
            )

        if not faces:
            cv2.rectangle(annotated, (10, 10), (245, 44), (30, 41, 59), -1)
            cv2.putText(
                annotated,
                "No face detected",
                (20, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (148, 163, 184),
                2,
                cv2.LINE_AA,
            )
            return annotated

        for idx, face in enumerate(faces):
            x1, y1, x2, y2 = face.bbox
            color = (
                colors[idx]
                if colors is not None and idx < len(colors)
                else (34, 197, 94)
            )
            label = (
                labels[idx]
                if labels is not None and idx < len(labels)
                else f"Face {idx + 1} ({face.confidence:.2f})"
            )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            pill_top = max(0, y1 - text_h - 12)
            pill_right = min(frame_w, x1 + text_w + 12)
            cv2.rectangle(annotated, (x1, pill_top), (pill_right, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 6, max(text_h + 2, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

        return annotated
