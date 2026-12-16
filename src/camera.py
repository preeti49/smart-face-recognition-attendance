"""Thread-safe OpenCV webcam management and frame encoding utilities."""

import platform
import threading
from typing import Optional

import cv2
import numpy as np

from config import Config


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or stops delivering frames."""


class CameraManager:
    """Thread-safe wrapper around OpenCV VideoCapture for live frame acquisition."""

    def __init__(
        self,
        camera_index: int = Config.CAMERA_INDEX,
        width: int = Config.FRAME_WIDTH,
        height: int = Config.FRAME_HEIGHT,
        fps: int = Config.CAMERA_FPS,
    ) -> None:
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._capture: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

    def _create_capture(self) -> cv2.VideoCapture:
        """Open VideoCapture using DirectShow on Windows first for reliable startup."""
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(self.camera_index)

    def open(self) -> None:
        """Open the webcam and configure target resolution and frame rate."""
        with self._lock:
            if self._capture is not None and self._capture.isOpened():
                return

            cap = self._create_capture()
            if not cap.isOpened():
                cap.release()
                raise CameraError(
                    f"Unable to open webcam at index {self.camera_index}. "
                    "Verify the camera is connected and not used by another app."
                )

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            self._capture = cap

    def is_opened(self) -> bool:
        """Return True if the underlying VideoCapture device is active."""
        with self._lock:
            return self._capture is not None and self._capture.isOpened()

    def read_frame(self) -> np.ndarray:
        """Capture and return a single BGR frame, raising CameraError on failure."""
        with self._lock:
            if self._capture is None or not self._capture.isOpened():
                raise CameraError("Camera is not opened.")
            ok, frame = self._capture.read()
            if not ok or frame is None or frame.size == 0:
                raise CameraError("Failed to read frame from webcam.")
            return frame

    def read_frame_safe(self) -> tuple[bool, Optional[np.ndarray], Optional[str]]:
        """Capture a frame without raising, suitable for live streaming endpoints."""
        try:
            if not self.is_opened():
                self.open()
            frame = self.read_frame()
            return True, frame, None
        except CameraError as exc:
            return False, None, str(exc)

    def release(self) -> None:
        """Release the webcam resource cleanly."""
        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    @staticmethod
    def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
        """Encode a BGR numpy image into JPEG bytes."""
        if frame is None or frame.size == 0:
            raise ValueError("Cannot encode an empty frame.")
        clamped_quality = max(10, min(100, int(quality)))
        ok, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), clamped_quality]
        )
        if not ok:
            raise RuntimeError("OpenCV failed to encode frame as JPEG.")
        return buffer.tobytes()

    @staticmethod
    def build_status_frame(
        message: str, width: int = Config.FRAME_WIDTH, height: int = Config.FRAME_HEIGHT
    ) -> np.ndarray:
        """Generate an informative dark status image when camera input is unavailable."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:] = (24, 30, 44)
        cv2.putText(
            canvas,
            "CAMERA UNAVAILABLE",
            (40, height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (96, 165, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            message[:68],
            (40, height // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas
