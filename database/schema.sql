-- Relational SQLite schema for Smart Face Recognition & Attendance Management System

CREATE TABLE IF NOT EXISTS admins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_code TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    department TEXT,
    email TEXT,
    consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Biometric embeddings stored separately from identity metadata.
-- Deleting a user cascades automatically to remove their biometric vector.
CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL CHECK (embedding_dim > 0),
    model_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL CHECK (sample_count > 0),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- UNIQUE(user_id, attendance_date) guarantees at most one attendance entry per person per day.
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    attendance_date TEXT NOT NULL,
    check_in_time TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    UNIQUE (user_id, attendance_date)
);

CREATE INDEX IF NOT EXISTS idx_users_user_code ON users(user_code);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
