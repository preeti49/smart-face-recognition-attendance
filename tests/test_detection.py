"""Automated tests for webcam management, low-light CLAHE, and face detection."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.camera import CameraError, CameraManager
from src.face_detection import DetectedFace, FaceDetector, enhance_low_light


class _FakeDetectorBackend:
    """Deterministic fake SCRFD backend for testing filtering, clipping, and sorting."""

    def __init__(self, bboxes: np.ndarray, kpss: np.ndarray) -> None:
        self._bboxes = bboxes
        self._kpss = kpss

    def detect(self, img: np.ndarray, max_num: int = 0, metric: str = "default"):
        return self._bboxes, self._kpss


def test_camera_manager_open_read_release_and_jpeg_encode() -> None:
    fake_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        with CameraManager(camera_index=0) as cam:
            assert cam.is_opened() is True
            frame = cam.read_frame()
            assert frame.shape == (480, 640, 3)
            jpeg_bytes = CameraManager.encode_jpeg(frame)
            assert jpeg_bytes.startswith(b"\xff\xd8")  # JPEG SOI marker
        mock_cap.release.assert_called_once()


def test_camera_manager_handles_unavailable_camera_safely() -> None:
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = CameraManager(camera_index=9)
        with pytest.raises(CameraError):
            cam.open()

        ok, frame, err = cam.read_frame_safe()
        assert ok is False
        assert frame is None
        assert err is not None

    status_img = CameraManager.build_status_frame("No webcam detected")
    assert status_img.shape == (480, 640, 3)


def test_enhance_low_light_triggers_only_on_dark_frames() -> None:
    dark_frame = np.full((120, 160, 3), 20, dtype=np.uint8)
    dark_frame[20:100, 40:120] = 45
    enhanced, was_enhanced = enhance_low_light(dark_frame, luma_threshold=75.0)
    assert was_enhanced is True
    assert enhanced.shape == dark_frame.shape

    bright_frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    same, was_enhanced_bright = enhance_low_light(bright_frame, luma_threshold=75.0)
    assert was_enhanced_bright is False
    assert np.array_equal(same, bright_frame)


def test_real_scrfd_detector_handles_blank_and_invalid_frames() -> None:
    detector = FaceDetector()

    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    faces, meta = detector.detect(blank_frame)
    assert faces == []
    assert meta["low_light_enhanced"] is True
    assert meta["face_count"] == 0

    annotated = FaceDetector.annotate_frame(
        blank_frame, faces, low_light_enhanced=meta["low_light_enhanced"]
    )
    assert annotated.shape == blank_frame.shape

    with pytest.raises(ValueError):
        detector.detect(np.array([]))


def test_detector_filters_confidence_size_clips_and_sorts_multi_face() -> None:
    # Boxes: [x1, y1, x2, y2, score]
    bboxes = np.array(
        [
            [10, 10, 90, 90, 0.90],      # valid small face (80x80 = 6400)
            [200, 100, 380, 300, 0.85],  # valid large face (180x200 = 36000)
            [0, 0, 30, 30, 0.95],        # too small (< 60 px)
            [400, 100, 500, 220, 0.35],  # below confidence threshold (0.60)
            [-15, -10, 80, 90, 0.80],    # out-of-bounds coords clipped to 0
        ],
        dtype=np.float32,
    )
    kpss = np.zeros((5, 5, 2), dtype=np.float32)

    detector = FaceDetector(
        confidence_threshold=0.60,
        min_face_size_px=60,
        detector_backend=_FakeDetectorBackend(bboxes, kpss),
    )

    frame = np.full((480, 640, 3), 140, dtype=np.uint8)
    faces, meta = detector.detect(frame)

    assert meta["raw_detections"] == 5
    assert meta["face_count"] == 3
    assert len(faces) == 3
    # Largest face sorted first
    assert faces[0].bbox == (200, 100, 380, 300)
    # Out-of-bounds face clipped cleanly to frame edges
    assert any(f.bbox == (0, 0, 80, 90) for f in faces)

    annotated = FaceDetector.annotate_frame(
        frame,
        faces,
        labels=["Alice (CS01)", "Bob (CS02)", "UNKNOWN"],
        colors=[(34, 197, 94), (34, 197, 94), (59, 130, 246)],
    )
    assert annotated.shape == frame.shape
