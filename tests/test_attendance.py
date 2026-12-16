"""Automated tests for attendance marking, deduplication, analytics, and CSV export."""

from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from config import TestConfig
from src.attendance import AttendanceService
from src.database import DatabaseManager
from src.face_detection import DetectedFace
from src.face_encoding import embedding_to_bytes, l2_normalize
from src.face_recognition import RecognitionResult


def _unit_bytes(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return embedding_to_bytes(l2_normalize(rng.normal(size=512).astype(np.float32)))


@pytest.fixture()
def att_env():
    db = DatabaseManager(TestConfig.DATABASE_PATH)
    db.initialize_schema()
    u1 = db.create_user_with_embedding(
        user_code="CS001",
        full_name="Aarav Sharma",
        department="CSE",
        email="aarav@example.com",
        consent_given=True,
        embedding_bytes=_unit_bytes(1),
        embedding_dim=512,
        model_name="buffalo_sc:arcface",
        sample_count=5,
    )
    u2 = db.create_user_with_embedding(
        user_code="EC002",
        full_name="Meera Nair",
        department="ECE",
        email="meera@example.com",
        consent_given=True,
        embedding_bytes=_unit_bytes(2),
        embedding_dim=512,
        model_name="buffalo_sc:arcface",
        sample_count=5,
    )
    service = AttendanceService(db)
    yield db, service, u1, u2
    db.close()


def test_unknown_face_never_records_attendance(att_env) -> None:
    db, service, _, _ = att_env
    unknown = RecognitionResult(
        matched=False,
        label="UNKNOWN",
        user_id=None,
        user_code=None,
        full_name=None,
        department=None,
        similarity=0.31,
        threshold=0.45,
    )
    event = service.mark_from_recognition(unknown, now=datetime(2026, 12, 16, 9, 15, 0))
    assert event.recorded is False
    assert event.status == "unknown"
    assert db.get_attendance_records() == []


def test_recognized_user_attendance_and_same_day_deduplication(att_env) -> None:
    _, service, u1, u2 = att_env
    res1 = RecognitionResult(
        matched=True,
        label="Aarav Sharma (CS001)",
        user_id=u1,
        user_code="CS001",
        full_name="Aarav Sharma",
        department="CSE",
        similarity=0.81,
        threshold=0.45,
    )
    res2 = RecognitionResult(
        matched=True,
        label="Meera Nair (EC002)",
        user_id=u2,
        user_code="EC002",
        full_name="Meera Nair",
        department="ECE",
        similarity=0.76,
        threshold=0.45,
    )
    unknown = RecognitionResult(
        matched=False,
        label="UNKNOWN",
        user_id=None,
        user_code=None,
        full_name=None,
        department=None,
        similarity=0.22,
        threshold=0.45,
    )

    dummy_face = DetectedFace(bbox=(0, 0, 100, 100), confidence=0.9, landmarks=None)
    events = service.mark_frame_results(
        [(dummy_face, res1), (dummy_face, res2), (dummy_face, unknown)],
        now=datetime(2026, 12, 16, 9, 0, 0),
    )
    assert [e.status for e in events] == ["recorded", "recorded", "unknown"]

    # Second scan same day for CS001 must be deduplicated
    dup_event = service.mark_from_recognition(res1, now=datetime(2026, 12, 16, 11, 30, 0))
    assert dup_event.recorded is False
    assert dup_event.status == "duplicate"

    # Next day scan succeeds
    next_day = service.mark_from_recognition(res1, now=datetime(2026, 12, 17, 9, 5, 0))
    assert next_day.recorded is True
    assert next_day.status == "recorded"

    summary = service.get_dashboard_summary(today="2026-12-16")
    assert summary["total_users"] == 2
    assert summary["total_records"] == 3
    assert summary["today_attendance"] == 2
    assert summary["attendance_percentage"] == 100.0
    assert len(summary["date_wise"]) == 2
    assert summary["date_wise"][0]["attendance_date"] == "2026-12-17"
    assert summary["date_wise"][0]["present_count"] == 1


def test_history_filtering_validation_and_pandas_csv_export(att_env) -> None:
    db, service, u1, u2 = att_env
    db.record_attendance(u1, "2026-12-16", "09:10:00", 0.84)
    db.record_attendance(u2, "2026-12-15", "09:20:00", 0.79)

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        service.get_history(date_filter="16-12-2026")

    csv_all = service.export_csv()
    df_all = pd.read_csv(StringIO(csv_all))
    assert list(df_all.columns) == [
        "User ID",
        "Full Name",
        "Department",
        "Date",
        "Check-in Time",
        "Similarity Score",
        "Recorded At",
    ]
    assert len(df_all) == 2

    csv_filtered = service.export_csv(date_filter="2026-12-16", search_query="Aarav")
    df_filtered = pd.read_csv(StringIO(csv_filtered))
    assert len(df_filtered) == 1
    assert df_filtered.iloc[0]["User ID"] == "CS001"

    empty_csv = service.export_csv(date_filter="2099-01-01")
    df_empty = pd.read_csv(StringIO(empty_csv))
    assert len(df_empty) == 0
    assert list(df_empty.columns) == list(df_all.columns)
