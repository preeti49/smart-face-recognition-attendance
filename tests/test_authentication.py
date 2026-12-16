"""Automated tests for password hashing, admin auth, and Flask route protection."""

from flask import Flask, jsonify, session
import pytest

from config import TestConfig
from src.authentication import (
    AuthService,
    hash_password,
    login_required,
    verify_password,
)
from src.database import DatabaseManager


@pytest.fixture()
def auth_env():
    """Provide initialized DB, AuthService, and a minimal Flask test app."""
    db = DatabaseManager(TestConfig.DATABASE_PATH)
    db.initialize_schema()
    auth = AuthService(db)

    app = Flask(__name__)
    app.config.from_object(TestConfig)

    @app.route("/login")
    def login():
        return "login-page", 200

    @app.route("/dashboard")
    @login_required
    def dashboard():
        return "dashboard-ok", 200

    @app.route("/api/protected")
    @login_required
    def api_protected():
        return jsonify({"admin_id": session["admin_id"]}), 200

    yield db, auth, app
    db.close()


def test_password_hashing_is_salted_and_verifiable() -> None:
    hash_one = hash_password("StrongPass#2026")
    hash_two = hash_password("StrongPass#2026")

    assert hash_one != "StrongPass#2026"
    assert hash_one != hash_two  # unique salt per hash
    assert verify_password("StrongPass#2026", hash_one) is True
    assert verify_password("WrongPass#2026", hash_one) is False


def test_weak_or_invalid_admin_inputs_rejected(auth_env) -> None:
    _, auth, _ = auth_env
    with pytest.raises(ValueError):
        auth.register_admin("ab", "ValidPass123")
    with pytest.raises(ValueError):
        auth.register_admin("admin1", "short")
    with pytest.raises(ValueError):
        auth.register_admin("admin1", "        ")


def test_admin_registration_and_authentication(auth_env) -> None:
    db, auth, _ = auth_env
    admin_id = auth.register_admin("admin_user", "SecureAdmin!99")
    assert admin_id > 0
    assert db.count_admins() == 1

    with pytest.raises(ValueError, match="already exists"):
        auth.register_admin("admin_user", "AnotherPass!99")

    verified = auth.authenticate("admin_user", "SecureAdmin!99")
    assert verified is not None
    assert verified["username"] == "admin_user"
    assert "password_hash" not in verified

    assert auth.authenticate("admin_user", "wrong-password") is None
    assert auth.authenticate("unknown_admin", "SecureAdmin!99") is None


def test_login_required_protects_html_and_api_routes(auth_env) -> None:
    _, _, app = auth_env
    client = app.test_client()

    html_resp = client.get("/dashboard")
    assert html_resp.status_code == 302
    assert "/login" in html_resp.headers["Location"]

    api_resp = client.get("/api/protected")
    assert api_resp.status_code == 401
    assert api_resp.get_json()["error"] == "Authentication required."

    with client.session_transaction() as sess:
        sess["admin_id"] = 1
        sess["admin_username"] = "admin_user"

    assert client.get("/dashboard").status_code == 200
    authed_api = client.get("/api/protected")
    assert authed_api.status_code == 200
    assert authed_api.get_json()["admin_id"] == 1
