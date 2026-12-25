"""Shared utilities for logging and input validation."""

import logging
import re
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.@-]{3,64}$")
USER_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{2,32}$")
NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z .'-]{1,79}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def setup_logging(log_file: Path, level: str = "INFO") -> logging.Logger:
    """Configure application logging to both rotating file and console.

    Args:
        log_file: Path to the log file. Parent directories are created automatically.
        level: Logging level name (e.g. 'INFO', 'DEBUG', 'WARNING').

    Returns:
        Configured application logger instance.
    """
    logger = logging.getLogger("face_attendance")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Avoid duplicating handlers when setup_logging is called across modules/tests
    if logger.handlers:
        return logger

    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(numeric_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def validate_username(username: str) -> str:
    """Validate and normalize an administrator username."""
    cleaned = (username or "").strip()
    if not USERNAME_PATTERN.match(cleaned):
        raise ValueError(
            "Username must be 3-64 characters and contain only letters, numbers, '.', '_', '-', or '@'."
        )
    return cleaned


def validate_password(password: str) -> str:
    """Validate password length and non-blank content."""
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters long.")
    if not password.strip():
        raise ValueError("Password cannot consist only of whitespace.")
    return password


def validate_user_code(user_code: str) -> str:
    """Validate and normalize a unique person identifier (e.g., CS2025001)."""
    cleaned = (user_code or "").strip().upper()
    if not USER_CODE_PATTERN.match(cleaned):
        raise ValueError(
            "User ID must be 2-32 characters and contain only letters, numbers, '_', or '-'."
        )
    return cleaned


def validate_full_name(full_name: str) -> str:
    """Validate and normalize a person's full name."""
    cleaned = " ".join((full_name or "").strip().split())
    if not NAME_PATTERN.match(cleaned):
        raise ValueError(
            "Full name must be 2-80 characters, start with a letter, and contain only letters, spaces, '.', \"'\", or '-'."
        )
    return cleaned


def validate_email(email: Optional[str]) -> Optional[str]:
    """Validate an optional email address."""
    if email is None:
        return None
    cleaned = email.strip().lower()
    if not cleaned:
        return None
    if len(cleaned) > 120 or not EMAIL_PATTERN.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


def validate_department(department: Optional[str]) -> Optional[str]:
    """Validate an optional department or group label."""
    if department is None:
        return None
    cleaned = " ".join(department.strip().split())
    if not cleaned:
        return None
    if len(cleaned) > 64:
        raise ValueError("Department must be 64 characters or fewer.")
    return cleaned


def validate_iso_date(date_str: str) -> str:
    """Validate a date string in YYYY-MM-DD format."""
    cleaned = (date_str or "").strip()
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Date must be in YYYY-MM-DD format.") from exc
    return cleaned
