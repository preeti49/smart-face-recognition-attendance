"""Attendance recording, daily deduplication, dashboard analytics, and CSV export."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from src.database import DatabaseManager
from src.face_detection import DetectedFace
from src.face_recognition import RecognitionResult
from src.utils import validate_iso_date


CSV_COLUMNS = [
    "user_code",
    "full_name",
    "department",
    "attendance_date",
    "check_in_time",
    "confidence_score",
    "created_at",
]

CSV_HEADER_MAP = {
    "user_code": "User ID",
    "full_name": "Full Name",
    "department": "Department",
    "attendance_date": "Date",
    "check_in_time": "Check-in Time",
    "confidence_score": "Similarity Score",
    "created_at": "Recorded At",
}


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula prefixes (=, +, -, @) in exported text cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@dataclass(frozen=True)
class AttendanceEvent:
    """Outcome of attempting to record attendance from a recognition decision."""

    user_id: Optional[int]
    user_code: Optional[str]
    full_name: Optional[str]
    similarity: float
    attendance_date: str
    check_in_time: str
    recorded: bool
    status: str  # "recorded" | "duplicate" | "unknown"
    message: str


class AttendanceService:
    """Manages attendance logging, deduplication, summary metrics, and CSV reports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def mark_from_recognition(
        self,
        result: RecognitionResult,
        now: Optional[datetime] = None,
    ) -> AttendanceEvent:
        """Record attendance for a matched face; reject UNKNOWN and same-day duplicates."""
        current = now or datetime.now()
        date_str = current.strftime("%Y-%m-%d")
        time_str = current.strftime("%H:%M:%S")

        if not result.matched or result.user_id is None:
            return AttendanceEvent(
                user_id=None,
                user_code=None,
                full_name=None,
                similarity=result.similarity,
                attendance_date=date_str,
                check_in_time=time_str,
                recorded=False,
                status="unknown",
                message="Unrecognized face (UNKNOWN); attendance not recorded.",
            )

        created, message = self.db.record_attendance(
            user_id=result.user_id,
            attendance_date=date_str,
            check_in_time=time_str,
            confidence_score=result.similarity,
        )
        return AttendanceEvent(
            user_id=result.user_id,
            user_code=result.user_code,
            full_name=result.full_name,
            similarity=result.similarity,
            attendance_date=date_str,
            check_in_time=time_str,
            recorded=created,
            status="recorded" if created else "duplicate",
            message=message,
        )

    def mark_frame_results(
        self,
        detections_and_results: list[tuple[DetectedFace, RecognitionResult]],
        now: Optional[datetime] = None,
    ) -> list[AttendanceEvent]:
        """Process all faces detected in one frame (supports multi-face check-in)."""
        timestamp = now or datetime.now()
        return [
            self.mark_from_recognition(result, now=timestamp)
            for _, result in detections_and_results
        ]

    def get_history(
        self,
        date_filter: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch filtered attendance records ordered from newest to oldest."""
        clean_date = validate_iso_date(date_filter) if date_filter and date_filter.strip() else None
        clean_search = search_query.strip() if search_query and search_query.strip() else None
        return self.db.get_attendance_records(
            date_filter=clean_date,
            search_query=clean_search,
            limit=limit,
        )

    def get_date_wise_summary(self, limit: int = 14) -> list[dict[str, Any]]:
        """Aggregate attendance counts and percentages per date using Pandas."""
        records = self.db.get_attendance_records()
        total_users = self.db.count_users()
        if not records:
            return []

        df = pd.DataFrame(records)
        grouped = (
            df.groupby("attendance_date", as_index=False)
            .agg(
                present_count=("user_id", "nunique"),
                avg_similarity=("confidence_score", "mean"),
            )
            .sort_values("attendance_date", ascending=False)
            .head(int(limit))
        )

        summary: list[dict[str, Any]] = []
        for row in grouped.to_dict(orient="records"):
            present = int(row["present_count"])
            pct = round((present / total_users) * 100.0, 2) if total_users > 0 else 0.0
            summary.append(
                {
                    "attendance_date": row["attendance_date"],
                    "present_count": present,
                    "total_users": total_users,
                    "attendance_percentage": pct,
                    "avg_similarity": round(float(row["avg_similarity"]), 4),
                }
            )
        return summary

    def get_dashboard_summary(
        self,
        today: Optional[str] = None,
        recent_limit: int = 8,
    ) -> dict[str, Any]:
        """Compile dashboard KPIs, recent check-ins, and date-wise breakdown."""
        today_str = (
            validate_iso_date(today)
            if today and today.strip()
            else datetime.now().strftime("%Y-%m-%d")
        )
        stats = self.db.get_attendance_stats(today_str)
        recent_activity = self.db.get_attendance_records(limit=recent_limit)
        date_wise = self.get_date_wise_summary(limit=14)
        return {
            **stats,
            "today_date": today_str,
            "recent_activity": recent_activity,
            "date_wise": date_wise,
        }

    def export_csv(
        self,
        date_filter: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> str:
        """Build a CSV attendance report using Pandas with optional filters."""
        records = self.get_history(date_filter=date_filter, search_query=search_query)
        if not records:
            df = pd.DataFrame(columns=CSV_COLUMNS)
        else:
            df = pd.DataFrame(records)[CSV_COLUMNS].copy()
            for col in ("user_code", "full_name", "department"):
                df[col] = df[col].fillna("").map(_sanitize_csv_cell)
            df["confidence_score"] = df["confidence_score"].round(4)

        df = df.rename(columns=CSV_HEADER_MAP)
        return df.to_csv(index=False)
