"""Integration tests for Flask pages, REST APIs, authentication, and CSV exports."""

import base64

import cv2
import numpy as np
import pytest

from app import create_app
from config import TestConfig
from src.camera import CameraManager
from src.face_detection import DetectedFace, FaceDetector
from src.face_encoding import FaceEncoder, l2_normalize


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.normal(size=512).astype(np.float32))


def _encode_tagged_jpeg(face_tag: int = 1, identity_seed: int = 7) -> str:
    # Use uncompressed-safe PNG inside data URL so tag values survive lossless encoding
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    img[0, 0, 0] = face_tag
    img[0, 0, 1] = identity_seed
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class _ApiStubDetector(FaceDetector):
    def __init__(self) -> None:
        self.confidence_threshold = 0.60
        self.min_face_size_px = 60
        self.low_light_threshold = 75.0

    def detect(self, frame: np.ndarray):
        tag = int(frame[0, 0, 0])
        if tag == 0:
            return [], {"low_light_enhanced": False, "raw_detections": 0, "face_count": 0}
        face = DetectedFace(bbox=(10, 10, 100, 100), confidence=0.95, landmarks=None)
        return [face], {"low_light_enhanced": False, "raw_detections": 1, "face_count": 1}


class _ApiStubEncoder(FaceEncoder):
    def __init__(self) -> None:
        self.model_pack = "stub"
        self.input_size = 112
        self.embedding_dim = 512
        self.model_name = "stub:arcface"

    def encode_face(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        return _unit_vec(int(frame[0, 0, 1]))


class _ApiStubCamera(CameraManager):
    def read_frame_safe(self):
        return False, None, "Simulated offline camera"

    def release(self) -> None:
        return None


@pytest.fixture()
def client():
    app = create_app(
        TestConfig,
        detector=_ApiStubDetector(),
        encoder=_ApiStubEncoder(),
        camera=_ApiStubCamera(),
    )
    services = app.extensions["services"]
    services["auth"].register_admin("admin1", "StrongPass#2026")
    with app.test_client() as test_client:
        yield test_client, app
    services["db"].close()


def _login_admin(test_client) -> None:
    resp = test_client.post(
        "/login",
        data={"username": "admin1", "password": "StrongPass#2026"},
        follow_redirects=False,
    )
    assert resp.status_code == 302


def test_health_and_auth_guards(client) -> None:
    test_client, _ = client

    health = test_client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    assert test_client.get("/dashboard").status_code == 302
    assert test_client.get("/api/users").status_code == 401

    bad_login = test_client.post(
        "/login", data={"username": "admin1", "password": "wrong"}
    )
    assert bad_login.status_code == 401

    _login_admin(test_client)
    assert test_client.get("/dashboard").status_code == 200
    assert test_client.get("/scanner").status_code == 200
    assert test_client.get("/register").status_code == 200
    assert test_client.get("/attendance").status_code == 200


def test_first_time_setup_flow_and_lockdown() -> None:
    app = create_app(
        TestConfig,
        detector=_ApiStubDetector(),
        encoder=_ApiStubEncoder(),
        camera=_ApiStubCamera(),
    )
    try:
        with app.test_client() as test_client:
            # With 0 admins, /login redirects to /setup
            login_redir = test_client.get("/login", follow_redirects=False)
            assert login_redir.status_code == 302
            assert "/setup" in login_redir.headers["Location"]
            assert test_client.get("/setup").status_code == 200

            # Mismatched passwords rejected
            bad_setup = test_client.post(
                "/setup",
                data={
                    "username": "rahul@gmail.com",
                    "password": "StrongPass#2026",
                    "confirm_password": "DifferentPass#2026",
                },
            )
            assert bad_setup.status_code == 400

            # Valid setup creates admin and signs straight into dashboard
            ok_setup = test_client.post(
                "/setup",
                data={
                    "username": "rahul@gmail.com",
                    "password": "StrongPass#2026",
                    "confirm_password": "StrongPass#2026",
                },
                follow_redirects=False,
            )
            assert ok_setup.status_code == 302
            assert "/dashboard" in ok_setup.headers["Location"]
            assert test_client.get("/dashboard").status_code == 200

            # Subsequent access to /setup is permanently locked
            assert test_client.get("/setup").status_code == 302
            assert test_client.post("/setup", data={}).status_code == 403
    finally:
        app.extensions["services"]["db"].close()


def test_end_to_end_registration_recognition_attendance_and_export(client) -> None:
    test_client, _ = client
    _login_admin(test_client)

    reg_frames = [_encode_tagged_jpeg(face_tag=1, identity_seed=15) for _ in range(5)]
    reg_resp = test_client.post(
        "/api/users/register",
        json={
            "user_code": "CS2025015",
            "full_name": "Riya Sen",
            "department": "CSE",
            "email": "riya@example.com",
            "consent_given": True,
            "frames": reg_frames,
        },
    )
    assert reg_resp.status_code == 201
    assert reg_resp.get_json()["user"]["user_code"] == "CS2025015"

    # Duplicate registration returns 409 Conflict
    dup_resp = test_client.post(
        "/api/users/register",
        json={
            "user_code": "CS2025015",
            "full_name": "Riya Sen",
            "consent_given": True,
            "frames": reg_frames,
        },
    )
    assert dup_resp.status_code == 409

    # Unregistered stranger (identity_seed=99) -> strictly UNKNOWN, no attendance
    unknown_resp = test_client.post(
        "/api/recognize",
        json={"image": _encode_tagged_jpeg(face_tag=1, identity_seed=99)},
    )
    assert unknown_resp.status_code == 200
    u_det = unknown_resp.get_json()["detections"][0]
    assert u_det["matched"] is False
    assert u_det["label"] == "UNKNOWN"
    assert u_det["attendance_status"] == "unknown"

    # Registered user -> matched and recorded
    match_resp = test_client.post(
        "/api/recognize",
        json={"image": _encode_tagged_jpeg(face_tag=1, identity_seed=15)},
    )
    assert match_resp.status_code == 200
    m_det = match_resp.get_json()["detections"][0]
    assert m_det["matched"] is True
    assert m_det["user_code"] == "CS2025015"
    assert m_det["attendance_status"] == "recorded"

    # Second scan same day -> matched but deduplicated
    second_resp = test_client.post(
        "/api/recognize",
        json={"image": _encode_tagged_jpeg(face_tag=1, identity_seed=15)},
    )
    assert second_resp.get_json()["detections"][0]["attendance_status"] == "duplicate"

    # Verify dashboard stats & CSV export
    dash = test_client.get("/api/dashboard").get_json()
    assert dash["total_users"] == 1
    assert dash["today_attendance"] == 1
    assert dash["attendance_percentage"] == 100.0

    csv_resp = test_client.get("/api/attendance/export")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.content_type
    csv_body = csv_resp.get_data(as_text=True)
    assert "CS2025015" in csv_body
    assert "Riya Sen" in csv_body

    # Threshold update validation & success (reject out-of-range, bool, missing)
    assert test_client.post("/api/settings/threshold", json={"threshold": 1.5}).status_code == 400
    assert test_client.post("/api/settings/threshold", json={"threshold": True}).status_code == 400
    assert test_client.post("/api/settings/threshold", json={}).status_code == 400
    ok_t = test_client.post("/api/settings/threshold", json={"threshold": 0.55})
    assert ok_t.status_code == 200
    assert ok_t.get_json()["threshold"] == pytest.approx(0.55)

    # Invalid payloads return 400 JSON cleanly
    assert test_client.post("/api/recognize", json={}).status_code == 400
    assert test_client.post("/api/users/register", json={"frames": "not-a-list"}).status_code == 400

    # Video feed gracefully yields status JPEG when no physical camera is available
    feed_resp = test_client.get("/video_feed")
    assert feed_resp.status_code == 200
    assert "multipart/x-mixed-replace" in feed_resp.content_type
    feed_bytes = feed_resp.get_data()
    assert b"\xff\xd8" in feed_bytes  # contains valid fallback JPEG frame

    # Delete user wipes biometric & attendance records
    del_resp = test_client.delete("/api/users/CS2025015")
    assert del_resp.status_code == 200
    assert test_client.get("/api/users").get_json()["users"] == []
    assert test_client.get("/api/attendance").get_json()["count"] == 0
