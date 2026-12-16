"""Automated tests for SQLite persistence, constraints, and input validation."""

import sqlite3

import numpy as np
import pytest

from config import TestConfig
from src.database import DatabaseManager
from src.utils import (
    validate_email,
    validate_full_name,
    validate_iso_date,
    validate_user_code,
)


def _synthetic_embedding(seed: int = 42, dim: int = 512) -> bytes:
    """Create a deterministic L2-normalized synthetic embedding for tests."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec.tobytes()


@pytest.fixture()
def db():
    """Provide a clean initialized in-memory SQLite database per test."""
    manager = DatabaseManager(TestConfig.DATABASE_PATH)
    manager.initialize_schema()
    yield manager
    manager.close()


def test_schema_tables_created(db: DatabaseManager) -> None:
    with db.connection() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    table_names = {row["name"] for row in rows}
    assert {"admins", "users", "face_embeddings", "attendance"}.issubset(table_names)


def test_create_and_fetch_user_with_embedding(db: DatabaseManager) -> None:
    emb_bytes = _synthetic_embedding(seed=1)
    user_id = db.create_user_with_embedding(
        user_code="CS2025001",
        full_name="Aarav Sharma",
        department="CSE",
        email="aarav@example.com",
        consent_given=True,
        embedding_bytes=emb_bytes,
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )
    assert user_id > 0

    fetched = db.get_user_by_code("CS2025001")
    assert fetched is not None
    assert fetched["full_name"] == "Aarav Sharma"
    assert fetched["sample_count"] == 5
    assert "embedding" not in fetched

    listed = db.list_users()
    assert len(listed) == 1
    assert "embedding" not in listed[0]

    embeddings = db.get_all_embeddings()
    assert len(embeddings) == 1
    assert embeddings[0]["embedding"] == emb_bytes


def test_duplicate_user_code_rejected(db: DatabaseManager) -> None:
    emb_bytes = _synthetic_embedding(seed=2)
    db.create_user_with_embedding(
        user_code="CS2025002",
        full_name="Priya Nair",
        department="CSE",
        email=None,
        consent_given=True,
        embedding_bytes=emb_bytes,
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )

    with pytest.raises(sqlite3.IntegrityError):
        db.create_user_with_embedding(
            user_code="CS2025002",
            full_name="Duplicate User",
            department="ECE",
            email=None,
            consent_given=True,
            embedding_bytes=emb_bytes,
            embedding_dim=512,
            model_name="synthetic-arcface",
            sample_count=5,
        )


def test_registration_requires_consent(db: DatabaseManager) -> None:
    with pytest.raises(ValueError, match="consent"):
        db.create_user_with_embedding(
            user_code="CS2025003",
            full_name="No Consent",
            department="CSE",
            email=None,
            consent_given=False,
            embedding_bytes=_synthetic_embedding(seed=3),
            embedding_dim=512,
            model_name="synthetic-arcface",
            sample_count=5,
        )


def test_delete_user_cascades_embeddings_and_attendance(db: DatabaseManager) -> None:
    user_id = db.create_user_with_embedding(
        user_code="CS2025004",
        full_name="Rohan Verma",
        department="IT",
        email=None,
        consent_given=True,
        embedding_bytes=_synthetic_embedding(seed=4),
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )
    created, _ = db.record_attendance(user_id, "2026-12-16", "09:30:00", 0.82)
    assert created is True

    assert db.delete_user_by_code("CS2025004") is True
    assert db.delete_user_by_code("CS2025004") is False
    assert db.get_user_by_code("CS2025004") is None
    assert db.get_all_embeddings() == []
    assert db.get_attendance_records() == []


def test_duplicate_daily_attendance_prevented(db: DatabaseManager) -> None:
    user_id = db.create_user_with_embedding(
        user_code="CS2025005",
        full_name="Meera Iyer",
        department="CSE",
        email=None,
        consent_given=True,
        embedding_bytes=_synthetic_embedding(seed=5),
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )

    first_ok, msg1 = db.record_attendance(user_id, "2026-12-16", "09:00:00", 0.78)
    second_ok, msg2 = db.record_attendance(user_id, "2026-12-16", "10:15:00", 0.81)
    next_day_ok, _ = db.record_attendance(user_id, "2026-12-17", "09:05:00", 0.79)

    assert first_ok is True
    assert "recorded" in msg1.lower()
    assert second_ok is False
    assert "already" in msg2.lower()
    assert next_day_ok is True

    stats = db.get_attendance_stats("2026-12-16")
    assert stats["total_users"] == 1
    assert stats["total_records"] == 2
    assert stats["today_attendance"] == 1
    assert stats["attendance_percentage"] == 100.0


def test_attendance_filters_and_sql_injection_safety(db: DatabaseManager) -> None:
    u1 = db.create_user_with_embedding(
        user_code="CS01",
        full_name="Ananya Roy",
        department="CSE",
        email=None,
        consent_given=True,
        embedding_bytes=_synthetic_embedding(seed=6),
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )
    u2 = db.create_user_with_embedding(
        user_code="EC02",
        full_name="Kabir Khan",
        department="ECE",
        email=None,
        consent_given=True,
        embedding_bytes=_synthetic_embedding(seed=7),
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )
    db.record_attendance(u1, "2026-12-16", "09:00:00", 0.75)
    db.record_attendance(u2, "2026-12-15", "09:05:00", 0.77)

    assert len(db.get_attendance_records(date_filter="2026-12-16")) == 1
    assert len(db.get_attendance_records(search_query="Kabir")) == 1

    # Parameterized query treats SQL injection payload and LIKE wildcards as literal text
    injected = db.get_attendance_records(search_query="' OR '1'='1")
    assert injected == []
    assert db.get_attendance_records(search_query="%") == []
    assert db.count_users() == 2


def test_file_backed_database_persistence(tmp_path) -> None:
    db_file = tmp_path / "persisted.db"
    db1 = DatabaseManager(db_file)
    db1.initialize_schema()
    db1.create_user_with_embedding(
        user_code="IT101",
        full_name="Neha Patel",
        department="IT",
        email=None,
        consent_given=True,
        embedding_bytes=_synthetic_embedding(seed=8),
        embedding_dim=512,
        model_name="synthetic-arcface",
        sample_count=5,
    )

    db2 = DatabaseManager(db_file)
    fetched = db2.get_user_by_code("IT101")
    assert fetched is not None
    assert fetched["full_name"] == "Neha Patel"


def test_input_validators() -> None:
    assert validate_user_code(" cs_2025-01 ") == "CS_2025-01"
    assert validate_full_name("  Aarav   Sharma ") == "Aarav Sharma"
    assert validate_email("User@Example.COM") == "user@example.com"
    assert validate_email("   ") is None
    assert validate_iso_date("2026-12-16") == "2026-12-16"

    with pytest.raises(ValueError):
        validate_user_code("!")
    with pytest.raises(ValueError):
        validate_full_name("123Invalid")
    with pytest.raises(ValueError):
        validate_email("not-an-email")
    with pytest.raises(ValueError):
        validate_iso_date("16-12-2026")
