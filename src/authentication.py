"""Administrator authentication, password hashing, and Flask route protection."""

import sqlite3
from functools import wraps
from typing import Any, Callable, Optional

from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from src.database import DatabaseManager
from src.utils import validate_password, validate_username


def hash_password(password: str) -> str:
    """Validate and hash a plaintext password using salted scrypt."""
    valid_password = validate_password(password)
    return generate_password_hash(valid_password, method="scrypt")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored password hash."""
    if not password or not password_hash:
        return False
    return check_password_hash(password_hash, password)


class AuthService:
    """Handles administrator registration and credential verification."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def register_admin(self, username: str, password: str) -> int:
        """Create a new administrator account with validated inputs and hashed password."""
        clean_username = validate_username(username)
        password_hash = hash_password(password)
        try:
            return self.db.create_admin(clean_username, password_hash)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Administrator '{clean_username}' already exists.") from exc

    def authenticate(self, username: str, password: str) -> Optional[dict[str, Any]]:
        """Verify credentials and return safe admin info (without password_hash) if valid."""
        clean_username = (username or "").strip()
        if not clean_username or not password:
            return None

        admin = self.db.get_admin_by_username(clean_username)
        if admin is None:
            return None

        if not verify_password(password, admin["password_hash"]):
            return None

        return {
            "id": admin["id"],
            "username": admin["username"],
            "created_at": admin["created_at"],
        }


def login_required(view_func: Callable[..., Any]) -> Callable[..., Any]:
    """Protect Flask routes and REST APIs so only authenticated admins can access them."""

    @wraps(view_func)
    def wrapped_view(*args: Any, **kwargs: Any) -> Any:
        if "admin_id" not in session:
            wants_json = (
                request.path.startswith("/api/")
                or request.is_json
                or request.accept_mimetypes.best == "application/json"
            )
            if wants_json:
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view
