# Smart Face Recognition & Attendance Management System

A modular, industry-structured **Face Recognition & Attendance Management System** built with **Python, OpenCV, InsightFace (SCRFD + ArcFace via ONNX Runtime), NumPy, Flask, SQLite, and Pandas**.

---

## 1. Project Overview

Manual roll calls and RFID/ID-card attendance systems suffer from time loss, proxy attendance, and manual spreadsheet errors. This application provides an administrator-authenticated web platform that detects faces in real time, aligns facial landmarks, extracts 512-dimensional ArcFace embeddings, matches identities via cosine similarity with a strict `UNKNOWN` threshold, and records deduplicated daily attendance in SQLite with Pandas CSV reporting.

## 2. Problem Statement & Objectives

- **Problem:** Build a secure, explainable, CPU-friendly automated attendance system without training deep neural networks from scratch or persisting unnecessary raw face photos.
- **Objectives:**
  1. Separate computer vision, persistence, authentication, and web routing into clean testable modules.
  2. Enforce participant consent and privacy-by-design (store only normalized embeddings in local SQLite, never raw registration images).
  3. Prevent duplicate daily attendance at both service and SQLite schema levels.
  4. Provide a responsive administrator dashboard with filtering, runtime threshold tuning, and CSV export.

## 3. Key Features

- **Administrator Authentication:** Salted `scrypt` password hashing, HTTP-only session cookies, and `@login_required` guards on both HTML pages (`302` redirect) and REST APIs (`401` JSON).
- **Multi-Sample Biometric Registration:** Captures 5 validated single-face webcam frames with mandatory participant consent, checks sample consistency, averages & normalizes embeddings, and supports cascade deletion.
- **Multi-Face Detection & Low-Light Enhancement:** SCRFD-500M (`det_500m.onnx`) detects multiple faces + 5 landmarks, with automatic LAB-channel CLAHE contrast enhancement in dim rooms and clear `"No face detected"` overlays.
- **ArcFace Embedding Recognition:** 5-point similarity alignment (`112x112`) + `w600k_mbf.onnx` inference + vectorized cosine similarity + fail-closed `UNKNOWN` enforcement below threshold.
- **Attendance & Analytics Dashboard:** Live KPI cards (Registered Users, Today's Attendance, Attendance %, Total Records), recent activity, Pandas date-wise summary, date/text search filters, and formula-safe CSV export.
- **Evaluation & Latency Benchmarking:** Dedicated CLI (`src/evaluation.py`) for Precision, Recall, FAR, FRR, detection rate, and CPU frame-processing speed.

## 4. Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.13.5 | Core backend, ML pipeline, and tests |
| **Web Framework** | Flask 3.1.3 | Application factory, Jinja2 views, REST APIs, Werkzeug auth |
| **Computer Vision** | OpenCV 5.1.0 | Webcam capture (`VideoCapture`), CLAHE low-light filter, affine alignment |
| **Pretrained ML** | InsightFace 2.2 + ONNX Runtime 1.32.0 | SCRFD face detection & ArcFace (`buffalo_sc`) embedding inference on CPU |
| **Numerical & Data** | NumPy 2.5.5, Pandas 3.1.2 | Vectorized cosine similarity, date-wise grouping, CSV reports |
| **Database** | SQLite 3 | Parameterized ACID relational storage (`UNIQUE` & `ON DELETE CASCADE`) |
| **Frontend** | HTML5, CSS3, Vanilla JS | Responsive sidebar dashboard, browser `getUserMedia()` + canvas overlays |
| **Testing** | pytest 9.2.0 | 35 automated unit & API integration tests |

## 5. System Architecture

See [docs/architecture.md](docs/architecture.md) for the full layered design, Mermaid data-flow diagram, and technology comparison rationale.

```text
app.py (Flask Factory & Thin Controllers)
 ├── src/authentication.py  ──> src/database.py (SQLite + schema.sql)
 ├── src/camera.py          ──> OpenCV VideoCapture / Browser getUserMedia
 ├── src/face_detection.py  ──> SCRFD-500M + CLAHE Low-Light Preprocessing
 ├── src/face_encoding.py   ──> 5-Point Alignment + ArcFace 512-D Inference
 ├── src/face_recognition.py──> Vectorized Cosine Similarity + UNKNOWN Gate
 ├── src/registration.py    ──> Multi-Frame Consistency + Consent + Cascade Delete
 ├── src/attendance.py      ──> Daily Deduplication + Pandas Analytics & CSV
 └── src/evaluation.py      ──> Precision / Recall / FAR / FRR / CPU Latency
```

## 6. Installation Instructions

```powershell
# 1. Clone the repository
git clone https://github.com/preeti49/smart-face-recognition-attendance.git
cd smart-face-recognition-attendance

# 2. Create a Python 3.13 virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Configure environment variables (recommended)
Copy-Item .env.example .env
# Edit .env and set a strong random FLASK_SECRET_KEY
```

## 7. How to Run the Application

```powershell
# 1. Initialize SQLite tables and create your administrator account interactively
python -m database.init_db

# 2. Start the Flask server (downloads buffalo_sc ONNX pack into models/ on first run if absent)
python app.py
```

Open **http://127.0.0.1:5000** in Chrome or Edge, sign in with your admin account, and explore:
- **Dashboard** (`/dashboard`)
- **Live Scanner** (`/scanner`)
- **Register User** (`/register`)
- **Attendance Logs** (`/attendance`)

### Running Tests & Benchmarks
```powershell
# Run all 35 unit and API integration tests
pytest -v

# Benchmark CPU frame-processing latency (640x480)
python -m src.evaluation --benchmark
```

## 8. Database Schema

Defined in [database/schema.sql](database/schema.sql) with `PRAGMA foreign_keys = ON`:
- **`admins`**: `id`, `username` (UNIQUE), `password_hash` (salted `scrypt`), `created_at`
- **`users`**: `id`, `user_code` (UNIQUE), `full_name`, `department`, `email`, `consent_given` (`CHECK IN (0,1)`), `created_at`
- **`face_embeddings`**: `id`, `user_id` (UNIQUE FK -> `users.id ON DELETE CASCADE`), `embedding` (BLOB float32), `embedding_dim`, `model_name`, `sample_count`, `created_at`
- **`attendance`**: `id`, `user_id` (FK -> `users.id ON DELETE CASCADE`), `attendance_date`, `check_in_time`, `confidence_score`, `created_at`, **`UNIQUE(user_id, attendance_date)`**

## 9. Machine Learning Workflow

See [docs/algorithms.md](docs/algorithms.md) and [models/README.md](models/README.md) for mathematical details covering:
1. Image acquisition $\rightarrow$ 2. Low-light CLAHE + SCRFD detection $\rightarrow$ 3. 5-landmark similarity alignment (`112x112`) $\rightarrow$ 4. `[-1, 1]` normalization $\rightarrow$ 5. ArcFace 512-D $L_2$-normalized embedding $\rightarrow$ 6. Cosine similarity $\rightarrow$ 7. Threshold decision ($\tau = 0.45$) $\rightarrow$ 8. Fail-closed `UNKNOWN` handling.

## 10. Screenshots

*To add screenshots after running locally without exposing real people's faces or personal biometric data, capture UI previews using synthetic/demo names and place non-biometric UI screenshots under `docs/screenshots/` (note: `.gitignore` blocks accidental image commits outside `static/images/` unless explicitly allowed).*
- **Admin Login Screen** (`/login`)
- **Dashboard Overview & Threshold Tuner** (`/dashboard`)
- **Live Recognition Scanner & Canvas Overlay** (`/scanner`)
- **Biometric User Registration & Directory** (`/register`)
- **Filterable Attendance History & CSV Export** (`/attendance`)

## 11. Limitations

- **No Hardware Liveness Detection:** Standard 2D RGB webcam frames cannot reliably detect printed photos or screen-replay spoofing attempts; physical operator supervision is required.
- **CPU Throughput:** Measured at ~`116.94 ms/frame` (`~8.55 FPS`) on `640x480` frames using `buffalo_sc` on CPU; sufficient for 1-second attendance check-ins, not high-speed multi-camera CCTV.
- **Extreme Pose/Occlusion:** Heavy face masks, sunglasses, or sharp side profiles (>45°) reduce detection and similarity scores.
- **Single-Node SQLite:** Ideal for local/classroom deployments; concurrent multi-building deployments would migrate to PostgreSQL.

## 12. Future Improvements

- Add **Presentation Attack Detection (PAD)** / blink-challenge or IR/depth camera liveness verification.
- Migrate gallery matching to **FAISS / pgvector** if scaling beyond tens of thousands of enrolled users.
- Add **Role-Based Access Control (RBAC)** (super-admin vs. faculty viewer) and audit logs.
- Package with **Docker** and Gunicorn/Waitress behind HTTPS for production campus deployment.

## 13. Placement Interview Preparation

See [docs/interview_questions.md](docs/interview_questions.md) for **80 curated interview questions and answers** (30 Basic, 30 Intermediate, 20 Advanced) covering every layer of this system.
