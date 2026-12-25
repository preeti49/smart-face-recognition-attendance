# System Architecture & Technology Choices

> **Status:** Final Stage 12 Architecture Reference (synchronized with implemented codebase).

## 1. Architectural Philosophy

The **Smart Face Recognition & Attendance Management System** follows a **layered, modular architecture** built around **Separation of Concerns (SoC)** and **Single Responsibility Principle (SRP)**:

1. **Presentation Layer (`templates/`, `static/`):** Responsive HTML/CSS/JavaScript UI communicating with the backend via server-rendered views and JSON REST APIs.
2. **Web / Controller Layer (`app.py`):** Thin Flask application factory and route/API blueprint wiring. Validates HTTP inputs, enforces authentication, delegates work to `src/` services, and formats HTTP/JSON responses. Contains **no** computer vision or SQL logic.
3. **Service & ML Pipeline Layer (`src/`):** Independent, testable Python modules for camera capture, face detection, alignment/encoding, recognition matching, attendance rules, and authentication.
4. **Data & Persistence Layer (`database/`, `src/database.py`):** SQLite relational schema, connection lifecycle, and parameterized SQL queries.
5. **Configuration & Observability (`config.py`, `logs/`):** Environment-driven configuration (`Config`, `TestConfig`) and structured application logging.

---

## 2. Project Directory Structure & Enhancements

```text
Face-Detection/
├── app.py                   # Flask app factory & route/API controllers (thin layer)
├── config.py                # Centralized Config & TestConfig (paths, thresholds, security)
├── requirements.txt         # Pinned, compatible Python dependencies (Stage 3)
├── README.md                # Project documentation
├── .gitignore               # Excludes .venv, DBs, logs, model weights, and biometric data
│
├── src/                     # Core business logic & ML pipeline packages
│   ├── __init__.py
│   ├── camera.py            # Thread-safe OpenCV VideoCapture manager & JPEG encoding
│   ├── face_detection.py    # Multi-face SCRFD detection, low-light CLAHE, landmarks
│   ├── face_encoding.py     # Landmark alignment, preprocessing & 512-D ArcFace encoding
│   ├── face_recognition.py  # Vectorized cosine similarity matching & UNKNOWN handling
│   ├── registration.py      # Multi-frame enrollment validation, consent & user deletion
│   ├── attendance.py        # Attendance marking, daily deduplication, Pandas CSV export
│   ├── database.py          # SQLite connection helper & parameterized CRUD queries
│   ├── authentication.py    # Salted scrypt password hashing & @login_required guard
│   ├── evaluation.py        # Precision, Recall, FAR, FRR & CPU latency benchmark
│   └── utils.py             # Rotating logging setup & strict input validators
│
├── models/                  # Model configuration & technical docs (ONNX weights gitignored)
│   ├── __init__.py
│   ├── model_config.py      # Thread-safe cached FaceAnalysis CPU loader
│   └── README.md
├── database/                # Schema definitions & database initialization scripts
│   ├── __init__.py
│   ├── schema.sql
│   └── init_db.py
├── templates/               # Jinja2 HTML templates (base, login, index, register, attendance, dashboard)
├── static/                  # Frontend CSS, JS, and vector brand logo
├── logs/                    # Runtime logs (gitignored)
├── tests/                   # Automated unit & integration tests (35 pytest tests)
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_attendance.py
│   ├── test_authentication.py
│   ├── test_database.py
│   ├── test_detection.py
│   ├── test_evaluation.py
│   └── test_recognition.py
│   └── test_registration.py
└── docs/                    # Architecture, algorithms & interview preparation docs
    ├── architecture.md
    ├── algorithms.md
    └── interview_questions.md
```

### Architectural Improvements Over a Minimal Skeleton
- **Added `logs/` directory:** Keeps operational logs separate from source code for easier debugging and auditability.
- **Added `src/__init__.py` and `tests/__init__.py`:** Makes modules cleanly importable as Python packages without `sys.path` workarounds.
- **Added `TestConfig` in `config.py`:** Uses an isolated `:memory:` SQLite database during automated tests so test runs never touch live attendance or biometric records.
- **Zero persistent raw face images:** Raw webcam frames used during registration are processed in RAM to compute embeddings and discarded immediately after validation.

---

## 3. High-Level Data Flow

```mermaid
flowchart LR
    Cam["Webcam (OpenCV)"] --> Det["Face Detection & Landmarks"]
    Det -->|"No face"| Idle["Display Status: No Face"]
    Det -->|"Face(s) + Landmarks"| Align["Crop, Align & Preprocess"]
    Align --> Enc["Pretrained Embedding Model (512-D / 128-D)"]
    Enc -->|"Registration Mode"| Reg["Average N Samples -> L2 Normalize -> Store in SQLite"]
    Enc -->|"Recognition Mode"| Match["Cosine Similarity vs Registered Embeddings"]
    Match -->|"score >= threshold"| Known["Display Name + ID -> Mark Attendance (1/day)"]
    Match -->|"score < threshold"| Unknown["Display UNKNOWN (No Attendance)"]
```

### Key Design Separation: Detection vs. Recognition
- **Face Detection** answers *"Where are the faces in this image?"* (returns bounding boxes + facial landmarks).
- **Face Recognition** answers *"Whose face is inside this bounding box?"* (maps aligned face pixels to an embedding vector and compares it against enrolled identities).
Separating `face_detection.py`, `face_encoding.py`, and `face_recognition.py` lets us swap or benchmark either model independently without rewriting attendance or Flask routes.

---

## 4. Technology Stack & Decision Rationale

| Layer | Chosen Technology | Why Chosen | Alternative Considered & Why Not Selected |
| :--- | :--- | :--- | :--- |
| **Language** | Python 3.13.5 | Mature CV/ML wheel availability on Windows; clear syntax | Python 3.14.7 (too new; binary wheels for CV/ONNX packages often lag) |
| **Camera & Image Ops** | OpenCV (`opencv-python`) | Fast C++ backend for `VideoCapture`, CLAHE lighting normalization, affine alignment (`warpAffine`), and annotation | PIL/Pillow alone (lacks real-time webcam capture & CV primitives) |
| **Pretrained ML Runtime** | InsightFace (ArcFace) via ONNX Runtime CPU *(fallback: OpenCV YuNet + SFace ONNX)* | Pretrained angular-margin embeddings give strong separability on CPU without training from scratch; ONNX Runtime optimizes CPU inference | Training a CNN from scratch (needs millions of labeled faces & GPUs); `dlib` (`face_recognition` library often fails to compile on Windows without specific CMake/C++ setups) |
| **Numerical Math** | NumPy | Vectorized $L_2$ normalization and dot-product cosine similarity in microseconds | Pure Python loops (orders of magnitude slower as enrolled users grow) |
| **Web Backend** | Flask | Explicit routing, lightweight, easy to explain every layer in interviews | Django (heavier ORM/admin abstractions hide SQL & architecture fundamentals) |
| **Database** | SQLite | Zero-config ACID RDBMS, enforces `UNIQUE(user_id, attendance_date)` at DB level, supports parameterized queries | CSV/JSON files (race conditions, no relational integrity); PostgreSQL (overkill for single-laptop setup, though schema remains portable) |
| **Reporting** | Pandas | Fast filtering, aggregation, and clean CSV export for attendance reports | Manual `csv` module formatting (more boilerplate for grouping/filtering) |
| **Frontend** | HTML5, CSS3, Vanilla JS | Responsive sidebar UI, Fetch API integration, zero Node build complexity | React/Next.js (adds build tooling unrelated to core Python/ML placement focus) |
| **Version Control** | Git & GitHub | Tracks clean incremental commits with `.gitignore` protecting secrets & biometrics | No VCS (unacceptable for industry-style workflow) |

---

## 5. Planned Database Schema (Preview for Stage 4)

The relational schema in SQLite will separate **admin accounts**, **registered users**, **biometric embeddings**, and **attendance records**:

1. **`admins`**: `id`, `username` (UNIQUE), `password_hash`, `created_at`
2. **`users`**: `id`, `user_code` (UNIQUE external ID e.g. `CS2025001`), `full_name`, `department`, `email`, `consent_given` (BOOLEAN), `created_at`
3. **`face_embeddings`**: `id`, `user_id` (FK -> `users.id` ON DELETE CASCADE), `embedding` (BLOB — float32 NumPy bytes), `model_name`, `sample_count`, `created_at`
4. **`attendance`**: `id`, `user_id` (FK -> `users.id` ON DELETE CASCADE), `attendance_date` (TEXT `YYYY-MM-DD`), `check_in_time` (TEXT `HH:MM:SS`), `confidence_score` (REAL), `created_at`, with **`UNIQUE(user_id, attendance_date)`** to guarantee duplicate prevention even under concurrent requests.

---

## 6. Security, Privacy & Limitations by Design

- **Password Security:** Admin passwords are never stored in plaintext; hashed with a salted key derivation function (`werkzeug.security`).
- **SQL Injection Prevention:** Every query uses SQLite `?` parameter binding; never string interpolation.
- **Biometric Data Protection:** Raw face images are never persisted to disk; embeddings are stored only in local gitignored SQLite and deleted automatically via `ON DELETE CASCADE` when a user is removed.
- **Fail-Closed Recognition:** If similarity $< \tau$ (threshold) or no faces are registered, identity is strictly `UNKNOWN` — never forced to the nearest match.
- **No False Liveness Claims:** Standard 2D webcam recognition cannot reliably detect printed photos, phone screens, or video replays (presentation attacks). True anti-spoofing requires hardware depth/IR sensors or dedicated liveness models, which is explicitly documented as a system limitation.
