"""SQLite persistence layer with parameterized queries and transaction safety."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from config import BASE_DIR


SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"


class DatabaseManager:
    """Manages SQLite connections, schema setup, and parameterized CRUD operations."""

    def __init__(self, db_path: Path | str, schema_path: Path = SCHEMA_PATH) -> None:
        self.db_path = str(db_path)
        self.schema_path = Path(schema_path)
        self._is_memory = self.db_path == ":memory:"
        self._memory_conn: Optional[sqlite3.Connection] = None

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        """Apply per-connection SQLite pragmas and Row factory."""
        conn.row_factory = sqlite3.Row
        # SQLite disables foreign-key CASCADE enforcement by default per connection
        conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection that commits or rolls back safely."""
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._configure_connection(self._memory_conn)
            conn = self._memory_conn
            close_after = False
        else:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            self._configure_connection(conn)
            close_after = True

        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if close_after:
                conn.close()

    def close(self) -> None:
        """Close persistent in-memory connection if open (mainly for tests)."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def initialize_schema(self) -> None:
        """Create tables and indexes defined in database/schema.sql."""
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self.connection() as conn:
            conn.executescript(schema_sql)

    # ------------------------------------------------------------------
    # Administrator Operations
    # ------------------------------------------------------------------
    def create_admin(self, username: str, password_hash: str) -> int:
        """Insert a new admin account and return its row ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                (username, password_hash),
            )
            return int(cursor.lastrowid)

    def get_admin_by_username(self, username: str) -> Optional[dict[str, Any]]:
        """Fetch an administrator record by username."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, created_at FROM admins WHERE username = ?",
                (username,),
            ).fetchone()
            return dict(row) if row else None

    def get_admin_by_id(self, admin_id: int) -> Optional[dict[str, Any]]:
        """Fetch safe administrator metadata by ID (excludes password hash)."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, username, created_at FROM admins WHERE id = ?",
                (admin_id,),
            ).fetchone()
            return dict(row) if row else None

    def count_admins(self) -> int:
        """Return total number of registered administrator accounts."""
        with self.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM admins").fetchone()
            return int(row["total"])

    # ------------------------------------------------------------------
    # User & Biometric Embedding Operations
    # ------------------------------------------------------------------
    def create_user_with_embedding(
        self,
        user_code: str,
        full_name: str,
        department: Optional[str],
        email: Optional[str],
        consent_given: bool,
        embedding_bytes: bytes,
        embedding_dim: int,
        model_name: str,
        sample_count: int,
    ) -> int:
        """Atomically register a user and their face embedding vector."""
        if not consent_given:
            raise ValueError("Explicit participant consent is required for biometric registration.")
        if not embedding_bytes:
            raise ValueError("Embedding payload cannot be empty.")

        with self.connection() as conn:
            user_cursor = conn.execute(
                """
                INSERT INTO users (user_code, full_name, department, email, consent_given)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_code, full_name, department, email, 1),
            )
            user_id = int(user_cursor.lastrowid)

            conn.execute(
                """
                INSERT INTO face_embeddings (
                    user_id, embedding, embedding_dim, model_name, sample_count
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, sqlite3.Binary(embedding_bytes), embedding_dim, model_name, sample_count),
            )
            return user_id

    def get_user_by_code(self, user_code: str) -> Optional[dict[str, Any]]:
        """Fetch user metadata (without raw biometric bytes) by unique user_code."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.user_code, u.full_name, u.department, u.email,
                       u.consent_given, u.created_at,
                       f.embedding_dim, f.model_name, f.sample_count
                FROM users u
                LEFT JOIN face_embeddings f ON f.user_id = u.id
                WHERE u.user_code = ?
                """,
                (user_code,),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[dict[str, Any]]:
        """Fetch user metadata (without raw biometric bytes) by primary key."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.user_code, u.full_name, u.department, u.email,
                       u.consent_given, u.created_at,
                       f.embedding_dim, f.model_name, f.sample_count
                FROM users u
                LEFT JOIN face_embeddings f ON f.user_id = u.id
                WHERE u.id = ?
                """,
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        """List all registered users without exposing raw biometric vectors."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT u.id, u.user_code, u.full_name, u.department, u.email,
                       u.consent_given, u.created_at,
                       f.embedding_dim, f.model_name, f.sample_count
                FROM users u
                LEFT JOIN face_embeddings f ON f.user_id = u.id
                ORDER BY u.created_at DESC, u.id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_user_by_code(self, user_code: str) -> bool:
        """Delete a user and cascade-delete their embeddings and attendance records."""
        with self.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM users WHERE user_code = ?",
                (user_code,),
            )
            return cursor.rowcount > 0

    def get_all_embeddings(self) -> list[dict[str, Any]]:
        """Retrieve registered embedding vectors and identity metadata for matching."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT u.id AS user_id, u.user_code, u.full_name, u.department,
                       f.embedding, f.embedding_dim, f.model_name
                FROM face_embeddings f
                INNER JOIN users u ON u.id = f.user_id
                ORDER BY u.id ASC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def count_users(self) -> int:
        """Return total number of registered users."""
        with self.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM users").fetchone()
            return int(row["total"])

    # ------------------------------------------------------------------
    # Attendance Operations
    # ------------------------------------------------------------------
    def record_attendance(
        self,
        user_id: int,
        attendance_date: str,
        check_in_time: str,
        confidence_score: float,
    ) -> tuple[bool, str]:
        """Insert a daily attendance record unless already present for that date.

        Returns:
            Tuple of (created, status_message).
        """
        try:
            with self.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO attendance (
                        user_id, attendance_date, check_in_time, confidence_score
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, attendance_date, check_in_time, float(confidence_score)),
                )
            return True, "Attendance recorded successfully."
        except sqlite3.IntegrityError as exc:
            # Distinguish duplicate daily attendance from invalid user_id FK errors
            with self.connection() as conn:
                existing = conn.execute(
                    "SELECT id FROM attendance WHERE user_id = ? AND attendance_date = ?",
                    (user_id, attendance_date),
                ).fetchone()
            if existing is not None:
                return False, "Attendance already recorded for today."
            raise ValueError("Cannot record attendance for unknown user.") from exc

    def get_attendance_records(
        self,
        date_filter: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Query attendance records with optional date and text search filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if date_filter:
            clauses.append("a.attendance_date = ?")
            params.append(date_filter)

        if search_query:
            escaped = (
                search_query.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like_term = f"%{escaped}%"
            clauses.append(
                "(u.user_code LIKE ? ESCAPE '\\' OR u.full_name LIKE ? ESCAPE '\\' OR COALESCE(u.department, '') LIKE ? ESCAPE '\\')"
            )
            params.extend([like_term, like_term, like_term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ?"
            params.append(int(limit))

        sql = f"""
            SELECT a.id, u.id AS user_id, u.user_code, u.full_name, u.department,
                   a.attendance_date, a.check_in_time, a.confidence_score, a.created_at
            FROM attendance a
            INNER JOIN users u ON u.id = a.user_id
            {where_sql}
            ORDER BY a.attendance_date DESC, a.check_in_time DESC, a.id DESC
            {limit_sql}
        """

        with self.connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(row) for row in rows]

    def get_attendance_stats(self, today_date: str) -> dict[str, Any]:
        """Compute summary metrics for the administrator dashboard."""
        with self.connection() as conn:
            total_users = int(
                conn.execute("SELECT COUNT(*) AS total FROM users").fetchone()["total"]
            )
            total_records = int(
                conn.execute("SELECT COUNT(*) AS total FROM attendance").fetchone()["total"]
            )
            today_attendance = int(
                conn.execute(
                    "SELECT COUNT(*) AS total FROM attendance WHERE attendance_date = ?",
                    (today_date,),
                ).fetchone()["total"]
            )

        attendance_percentage = (
            round((today_attendance / total_users) * 100.0, 2) if total_users > 0 else 0.0
        )
        return {
            "total_users": total_users,
            "total_records": total_records,
            "today_attendance": today_attendance,
            "attendance_percentage": attendance_percentage,
        }
