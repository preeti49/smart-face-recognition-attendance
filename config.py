"""Application configuration for the Smart Face Recognition & Attendance System.

Centralizes filesystem paths, Flask security settings, webcam parameters,
machine learning thresholds, and logging configuration. Environment variables
override defaults so sensitive values never need to be hardcoded.
"""

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv


# Root directory of the repository (used to build portable absolute paths)
BASE_DIR = Path(__file__).resolve().parent

# Load optional .env overrides if present (does not overwrite real env vars)
load_dotenv(BASE_DIR / ".env")


class Config:
    """Default application configuration."""

    # --- Project Directories ---
    SRC_DIR = BASE_DIR / "src"
    MODELS_DIR = BASE_DIR / "models"
    DATABASE_DIR = BASE_DIR / "database"
    LOGS_DIR = BASE_DIR / "logs"
    TEMPLATES_DIR = BASE_DIR / "templates"
    STATIC_DIR = BASE_DIR / "static"

    # --- Database ---
    DATABASE_PATH = Path(
        os.getenv("DATABASE_PATH", str(DATABASE_DIR / "attendance.db"))
    )

    # --- Flask & Security ---
    # Falls back to a random per-process key in development if FLASK_SECRET_KEY is unset.
    # In production, set FLASK_SECRET_KEY in the environment so sessions survive restarts.
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    MAX_CONTENT_LENGTH = 4 * 1024 * 1024  # 4 MB request size cap

    # --- Camera Settings ---
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
    FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "640"))
    FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "480"))
    CAMERA_FPS = int(os.getenv("CAMERA_FPS", "30"))

    # --- Computer Vision & ML Thresholds ---
    # Pretrained InsightFace model pack ('buffalo_sc' for fast CPU, 'buffalo_l' for ResNet50)
    MODEL_PACK_NAME = os.getenv("MODEL_PACK_NAME", "buffalo_sc")
    DETECTION_INPUT_SIZE = (640, 640)
    # Minimum detector confidence to accept a bounding box as a face
    DETECTION_CONFIDENCE_THRESHOLD = float(
        os.getenv("DETECTION_CONFIDENCE_THRESHOLD", "0.60")
    )
    # Mean LAB luminance below this triggers CLAHE contrast enhancement
    LOW_LIGHT_LUMA_THRESHOLD = float(os.getenv("LOW_LIGHT_LUMA_THRESHOLD", "75.0"))
    # Cosine similarity threshold for identity matching (higher = stricter match).
    # Must be tuned on a validation set to balance FAR and FRR.
    RECOGNITION_SIMILARITY_THRESHOLD = float(
        os.getenv("RECOGNITION_SIMILARITY_THRESHOLD", "0.45")
    )
    # Number of validated face frames averaged during user registration
    REGISTRATION_SAMPLE_COUNT = int(os.getenv("REGISTRATION_SAMPLE_COUNT", "5"))
    # Minimum face bounding-box side length (pixels) to avoid low-resolution embeddings
    MIN_FACE_SIZE_PX = int(os.getenv("MIN_FACE_SIZE_PX", "60"))

    # --- Logging ---
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = Path(os.getenv("LOG_FILE", str(LOGS_DIR / "app.log")))


class TestConfig(Config):
    """Isolated configuration used by automated tests."""

    TESTING = True
    SECRET_KEY = "test-only-secret-key"
    DATABASE_PATH = Path(":memory:")
