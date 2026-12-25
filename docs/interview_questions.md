# Placement Interview Preparation Guide (80 Q&As + Design Decisions)

This guide covers **30 Basic**, **30 Intermediate**, and **20 Advanced** technical interview questions tailored to your **Smart Face Recognition & Attendance Management System**, plus the exact engineering rationale behind every major architectural choice.

---

## Key Project Decisions Cheat-Sheet (Quick 60-Second Pitch)
- **Why pretrained InsightFace (`buffalo_sc`) instead of training a CNN?** Training ArcFace from scratch needs millions of labeled faces (e.g., WebFace600K/MS1MV2) and GPU clusters; pretrained ONNX weights give strong 512-D embeddings on a CPU laptop in ~117 ms/frame.
- **Why `buffalo_sc` + ONNX Runtime over `dlib`?** `dlib` often fails C++/CMake compilation on Windows, whereas `onnxruntime` installs cleanly via wheels and runs optimized CPU graphs.
- **Why `512-D` embeddings + cosine similarity over raw pixel comparison?** Raw pixels break under slight shifts/lighting; embeddings capture geometric identity on a unit hypersphere where cosine similarity simplifies to a fast dot product (`gallery_matrix @ probe`).
- **Why SQLite with `UNIQUE(user_id, attendance_date)`?** Enforces daily deduplication atomically at the database constraint level (not just Python `if` checks), uses parameterized `?` queries against SQL injection, and cascades deletion to biometric vectors (`ON DELETE CASCADE`).
- **Why Flask Application Factory (`create_app`)?** Separates HTTP routing from CV/DB logic (`src/`) and enables dependency injection of `TestConfig` (`:memory:` SQLite) and test doubles in `pytest`.

---

## Part 1: Basic Questions (Q1–Q30)

### 1. What is the difference between a Python list and a NumPy `ndarray`?
A Python `list` stores pointers to heterogeneous heap-allocated Python objects, which causes per-element type-checking overhead in loops. A NumPy `ndarray` stores homogeneous data (such as `float32` embeddings or `uint8` pixels) in contiguous memory, enabling vectorized C-level operations like `gallery_matrix @ probe` without Python loops.

### 2. Why did you use Python dataclasses like `DetectedFace` and `RecognitionResult`?
`@dataclass(frozen=True)` reduces boilerplate (`__init__`, `__repr__`, `__eq__`) while giving clear static types and immutability. Making recognition results immutable guarantees downstream services (like `AttendanceService`) cannot accidentally mutate a match score or `user_id` mid-flight.

### 3. What is a virtual environment (`.venv`), and why use Python 3.13.5 instead of 3.14.7?
A virtual environment isolates project dependencies (`Flask==3.1.3`, `insightface==2.2`) from global Python packages so different projects never conflict. We chose Python 3.13.5 because CV/ONNX binary wheels (`onnxruntime`, `scipy`, `opencv-python`) were already mature and compatible on 3.13, avoiding compilation issues on brand-new 3.14.

### 4. What is `__init__.py` in `src/` and `tests/`?
`__init__.py` marks a directory as a regular Python package so imports like `from src.database import DatabaseManager` work predictably across tools, `pytest`, and `python -m database.init_db` without manipulating `sys.path`.

### 5. What is a context manager (`with` statement), and how did you use it?
A context manager implements `__enter__` and `__exit__` (or uses `@contextmanager`) to guarantee setup and cleanup even when exceptions occur. We used it in `DatabaseManager.connection()` (to commit/rollback and close SQLite connections) and `CameraManager` (to automatically call `release()` on the webcam).

### 6. What color channel order does OpenCV use by default, and why does it matter?
OpenCV reads frames in **BGR** (Blue, Green, Red) order, whereas many deep learning models and web/PIL libraries expect **RGB**. Inside InsightFace's `ArcFaceONNX.get_feat()`, `cv2.dnn.blobFromImages(..., swapRB=True)` swaps B and R before feeding the neural network.

### 7. What is the difference between Face Detection and Face Recognition?
**Face Detection** answers *"Where are faces in the image?"* and outputs bounding boxes `(x1, y1, x2, y2)` and landmarks. **Face Recognition** answers *"Who is this person?"* by converting an aligned face crop into an embedding vector and comparing it against registered identities.

### 8. Why do we draw bounding boxes and `"No face detected"` overlays in `FaceDetector.annotate_frame()`?
Visual feedback makes the system transparent and debuggable: green boxes show recognized `Name (ID)`, red boxes show `UNKNOWN`, and `"No face detected"` tells the operator immediately if lighting, framing, or camera focus needs adjustment instead of silently failing.

### 9. What is a Convolutional Neural Network (CNN) in simple terms?
A CNN is a neural network that slides learned small filters (kernels) across an image to extract spatial hierarchies — early layers detect edges and textures, deeper layers detect eyes/nose shapes, and final layers encode identity-level abstractions.

### 10. What is a face embedding?
A face embedding is a fixed-length numerical vector (here `512` `float32` numbers) produced by a neural network that summarizes a person's facial geometry such that embeddings of the same person lie close together and different people lie far apart.

### 11. Why don't we compare raw face images pixel-by-pixel?
Raw pixels change drastically with slight head movement, room brightness, shadows, or camera angle. Two photos of the same person taken 1 second apart can have huge pixel differences, whereas a trained CNN embedding stays consistent across minor pose and lighting changes.

### 12. What is cosine similarity, and what is its range?
Cosine similarity measures the cosine of the angle $\theta$ between two vectors:
$$\cos(\theta) = \frac{a \cdot b}{\|a\|_2 \|b\|_2}$$
Its range is `[-1.0, 1.0]`: `1.0` means identical direction, `0.0` means orthogonal (unrelated), and `-1.0` means opposite direction.

### 13. What is Euclidean ($L_2$) distance?
Euclidean distance is the straight-line distance between two points in $D$-dimensional space: $\|a - b\|_2 = \sqrt{\sum_{i=1}^D (a_i - b_i)^2}$. Smaller values mean more similar vectors (`0.0` for identical vectors).

### 14. Why do we $L_2$-normalize every face embedding?
Normalizing $\hat{v} = v / \|v\|_2$ forces every embedding to have length `1.0`. Once vectors are unit-length, cosine similarity equals a simple dot product ($\hat{a} \cdot \hat{b}$), removing scale noise and speeding up matching.

### 15. What happens when an unrecognized person stands in front of the camera?
If the highest similarity score is strictly below `RECOGNITION_SIMILARITY_THRESHOLD` (`0.45`) or the database has 0 users, `FaceRecognizer.identify()` fails closed and returns `matched=False, label="UNKNOWN"`. `AttendanceService` never inserts an attendance row for `UNKNOWN`.

### 16. What is Flask, and why did you choose it over Django?
Flask is a lightweight Python WSGI micro-framework. Unlike Django, Flask does not impose a rigid ORM or admin generator, letting us build and clearly explain our own parameterized SQLite layer, `scrypt` authentication, REST APIs, and service architecture in interviews.

### 17. What is a REST API, and what HTTP methods did your project use?
REST (Representational State Transfer) exposes resources over stateless HTTP endpoints using JSON. Our app uses `GET` (`/api/users`, `/api/attendance`, `/api/dashboard`), `POST` (`/api/recognize`, `/api/users/register`, `/api/settings/threshold`), and `DELETE` (`/api/users/<user_code>`).

### 18. What do HTTP status codes `200`, `201`, `302`, `400`, `401`, `404`, `409`, and `413` mean in your app?
- `200 OK`: Successful read/recognition/deletion.
- `201 Created`: New user registered via `/api/users/register`.
- `302 Found`: Redirect (e.g., unauthenticated browser user redirected to `/login`).
- `400 Bad Request`: Validation failure (bad date, missing consent, invalid image).
- `401 Unauthorized`: Unauthenticated `/api/...` call or bad login password.
- `404 Not Found`: Unknown route or deleting a non-existent `user_code`.
- `409 Conflict`: Attempting to register a duplicate `user_code`.
- `413 Payload Too Large`: Request exceeds `MAX_CONTENT_LENGTH` (4 MB).

### 19. Why use SQLite instead of storing attendance in CSV or JSON files?
SQLite provides ACID transactions, concurrent read/write safety (with WAL mode), foreign-key constraints (`ON DELETE CASCADE`), and `UNIQUE(user_id, attendance_date)` deduplication. Plain CSV/JSON files corrupt easily under concurrent writes and cannot enforce relational integrity.

### 20. What is a Primary Key vs. a Foreign Key in your schema?
A **Primary Key** (`users.id`) uniquely identifies each row in a table. A **Foreign Key** (`attendance.user_id REFERENCES users(id)`) links a child row to a valid parent row, ensuring orphan attendance or embedding records cannot exist.

### 21. What is a parameterized SQL query, and why is it mandatory?
Instead of string formatting (`f"... WHERE user_code = '{code}'"`), parameterized queries pass placeholders (`WHERE user_code = ?`, `(code,)`). The SQLite engine treats parameters strictly as literal data, completely preventing SQL injection attacks.

### 22. Why should you never store passwords in plaintext?
If a database file is ever leaked or accessed, plaintext passwords expose admin accounts (and reused passwords on other sites). Hashing with salted `scrypt` (`werkzeug.security`) ensures original passwords cannot be recovered even from the hash.

### 23. What is password salting?
A salt is a unique random string combined with each password before hashing. Because of salting, two admins with the exact same password produce completely different hashes, defeating precomputed rainbow-table attacks.

### 24. What is Pandas used for in this project?
Pandas (`src/attendance.py`) aggregates date-wise attendance counts and average similarity scores via `groupby("attendance_date").agg(...)` and exports filtered attendance tables cleanly to CSV via `DataFrame.to_csv(index=False)`.

### 25. What is informed consent in biometric systems, and how did you enforce it?
Participants must explicitly agree before their facial template is captured. Our UI requires checking the consent box, `RegistrationService` rejects `consent_given=False`, and SQLite enforces `CHECK (consent_given IN (0, 1))`.

### 26. Why does the system avoid storing raw webcam images on disk?
Raw face photographs are sensitive PII and consume storage. Processing frames in RAM (`decode_base64_frame`), extracting the `512-D` embedding, and discarding frames immediately reduces privacy risk while keeping the database compact.

### 27. What is `.gitignore`, and why did you put `*.db`, `*.npy`, and `models/models/` inside it?
`.gitignore` prevents untracked sensitive or bulky files from being committed to Git. Excluding `.venv/`, `*.db`, `logs/`, `*.jpg`/`*.npy`, and downloaded `.onnx` weights ensures secrets, biometric vectors, and multi-megabyte binaries never leak onto GitHub.

### 28. What is `pytest`, and why use `:memory:` SQLite in tests?
`pytest` is Python's standard test framework supporting fixtures and concise `assert` checks. Using `TestConfig` (`DATABASE_PATH = ":memory:"`) runs tests fast in RAM without touching or polluting the real `database/attendance.db`.

### 29. What is the difference between `GET` and `POST` in HTML forms (`/login` vs `/logout`)?
`GET` retrieves views idempotently without changing server state. `POST` submits state-changing actions like signing in (`/login`) or signing out (`/logout`), preventing unintended actions from link prefetching or browser caching.

### 30. Does standard 2D face recognition provide liveness detection?
**No.** A standard 2D RGB webcam measures texture/geometry in a flat frame and can be fooled by a printed photograph or phone screen replay. True anti-spoofing requires Presentation Attack Detection (PAD), blink/motion challenges, or depth/IR hardware — which we explicitly document as a limitation.

---

## Part 2: Intermediate Questions (Q31–Q60)

### 31. Explain how your `DatabaseManager` handles `:memory:` SQLite vs. file-backed SQLite.
In Python `sqlite3`, calling `sqlite3.connect(":memory:")` twice creates two separate empty databases. `DatabaseManager` detects `self._is_memory`, keeps one reusable connection (`check_same_thread=False`) for `:memory:` tests, and opens short-lived transactional connections with `PRAGMA journal_mode = WAL` for file-backed databases.

### 32. Why did you explicitly execute `PRAGMA foreign_keys = ON;` on every SQLite connection?
SQLite disables foreign-key enforcement (including `ON DELETE CASCADE`) by default for backward compatibility, and the setting is per-connection. Enabling it in `_configure_connection()` ensures `delete_user_by_code()` automatically deletes associated `face_embeddings` and `attendance` rows.

### 33. Why separate `users` and `face_embeddings` into two tables?
Separating identity metadata (`users`) from biometric vectors (`face_embeddings`) improves schema normalization and security: UI endpoints (`list_users()`) query `users` + metadata without ever loading or accidentally serializing raw embedding BLOBs, and future multi-model upgrades can store model versions cleanly.

### 34. How does your system prevent duplicate attendance on the same day under race conditions?
Even if two recognition frames arrive milliseconds apart for the same person, SQLite's `UNIQUE(user_id, attendance_date)` constraint rejects the second `INSERT` atomically with `sqlite3.IntegrityError`. `record_attendance()` catches it, verifies the existing row for that date, and returns `(False, "Attendance already recorded for today.")`.

### 35. Explain how `create_user_with_embedding()` guarantees atomicity.
Both the `INSERT INTO users` and `INSERT INTO face_embeddings` execute inside one `with self.connection() as conn:` block. If inserting the embedding fails (e.g., empty bytes or DB error), the context manager runs `conn.rollback()`, preventing half-registered users with no biometric template.

### 36. How does your `@login_required` decorator handle browser pages vs. REST API calls differently?
In `src/authentication.py`, `@login_required` checks `"admin_id" in session`. If unauthenticated, requests starting with `/api/` or sending/accepting JSON receive `401 {"error": "Authentication required."}` (so frontend `fetch()` gets clean JSON), whereas HTML page requests receive a `302` redirect to `/login`.

### 37. Explain the Flask Application Factory pattern (`create_app`) and why it matters.
Instead of creating a global `app = Flask(__name__)` at import time, `create_app(config_object, detector, encoder)` builds and wires services inside a function. This avoids circular imports, lets tests inject `TestConfig` and stub detectors/encoders, and allows multiple isolated app instances in one test process.

### 38. How does `CameraManager` avoid threading crashes during live streaming?
OpenCV's `VideoCapture` is not thread-safe. `CameraManager` wraps `open()`, `is_opened()`, `read_frame()`, and `release()` inside a `threading.Lock()`, and tries `cv2.CAP_DSHOW` first on Windows for faster camera initialization before falling back to the default backend.

### 39. How does `enhance_low_light()` improve detection without distorting facial colors?
It converts the BGR frame to **LAB** color space (`L` = lightness, `A`/`B` = green-red / blue-yellow chroma). Only when mean `L < 75.0` does it apply **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to the `L` channel alone, enhancing local facial contrast in dim rooms while preserving color balance.

### 40. Why does `FaceDetector` sort detected faces by bounding-box area descending and enforce `MIN_FACE_SIZE_PX`?
Faces smaller than `60x60` px lack sufficient facial detail for reliable 512-D embeddings and often represent background false positives. Sorting by area descending prioritizes the primary closest participant deterministically.

### 41. What is SCRFD, and what outputs does `det_500m.onnx` produce?
**SCRFD** (Sample and Computation Redistribution for Face Detection) is an anchor-based single-stage face detector optimized for efficiency. For each detected face at `(640, 640)` input, it outputs `[x1, y1, x2, y2, confidence]` plus **5 facial landmarks** (left eye, right eye, nose, left mouth, right mouth).

### 42. Why is face alignment (`align_face`) critical before extracting an embedding?
If a participant tilts their head 15°, an unaligned rectangular crop places their eyes and mouth at rotated coordinates inside the CNN's spatial grid. Using the 5 landmarks, `face_align.norm_crop` estimates a 2D similarity transform (`rotation + scale + translation`) and warps the face via `cv2.warpAffine` to a canonical `112x112` ArcFace template.

### 43. Explain the exact preprocessing steps before `w600k_mbf.onnx` runs inference.
Inside `ArcFaceONNX.get_feat`: the aligned `112x112` BGR image is swapped to RGB (`swapRB=True`), normalized via `(pixel - 127.5) / 127.5` into `[-1.0, 1.0]`, and transposed into a `float32` NCHW tensor of shape `(1, 3, 112, 112)`.

### 44. Why capture 5 frames and average their embeddings during registration?
A single webcam frame can suffer from micro-blur, slight blinking, or uneven shadow. Averaging 5 normalized embeddings and re-normalizing ($\hat{v}_{\text{mean}} / \|\hat{v}_{\text{mean}}\|_2$) yields a centroid representation on the unit hypersphere with lower variance.

### 45. Why does `RegistrationService` enforce both single-face-only and sample consistency during enrollment?
If 2 people appear in the registration frame, the system cannot tell whose face to associate with `user_code`. Additionally, `_verify_sample_consistency()` checks that every sample has cosine similarity $\ge 0.50$ with sample #1 so a person walking away mid-capture cannot corrupt the averaged template.

### 46. Prove the mathematical relationship between Cosine Similarity and Euclidean Distance for unit vectors.
For unit vectors $\|\hat{a}\|_2 = \|\hat{b}\|_2 = 1$:
$$\|\hat{a} - \hat{b}\|_2^2 = (\hat{a} - \hat{b}) \cdot (\hat{a} - \hat{b}) = \|\hat{a}\|_2^2 + \|\hat{b}\|_2^2 - 2(\hat{a} \cdot \hat{b}) = 2(1 - \cos\theta)$$
Thus Euclidean distance equals $\sqrt{2(1 - \cos\theta)}$, meaning nearest-neighbor ranking by smallest Euclidean distance and largest cosine similarity produce the exact same ordering.

### 47. How does `FaceRecognizer.identify()` match against $N$ users in one step?
`load_gallery()` stacks all enrolled $L_2$-normalized embeddings into a contiguous `(N, 512)` `float32` matrix. `identify()` executes `similarities = self._gallery_matrix @ probe`, computing all $N$ cosine similarities in one vectorized BLAS matrix-vector product.

### 48. Explain Precision, Recall, FAR, and FRR in a face recognition system.
- **Precision** $= \frac{TP}{TP + FP}$: fraction of accepted recognitions that were actually the right person.
- **Recall** $= \frac{TP}{TP + FN}$: fraction of genuine registered probes that were successfully recognized.
- **FAR (False Acceptance Rate)** $= \frac{\text{Impostors Accepted}}{\text{Total Impostor Attempts}}$: how often strangers are wrongly accepted.
- **FRR (False Rejection Rate)** $= \frac{\text{Genuine Users Rejected}}{\text{Total Genuine Attempts}}$: how often registered users are wrongly labeled `UNKNOWN`.

### 49. How does changing `RECOGNITION_SIMILARITY_THRESHOLD` affect FAR and FRR?
Increasing the threshold (e.g., `0.45` $\rightarrow$ `0.65`) makes matching stricter: **FAR decreases** (fewer impostor false matches), while **FRR increases** (more genuine users rejected under poor angles/lighting). Lowering it has the opposite effect.

### 50. Why distinguish Detection Accuracy from Recognition Accuracy?
If the detector misses a blurred face, the recognition model never even sees a crop (`detection failure`). Reporting detection rate (`faces_detected / total_images`) separately from recognition Precision/Recall/FAR/FRR tells engineers whether to tune `DETECTION_CONFIDENCE_THRESHOLD` + lighting or `RECOGNITION_SIMILARITY_THRESHOLD`.

### 51. What is ONNX and ONNX Runtime, and why use them here?
**ONNX** (Open Neural Network Exchange) is a framework-agnostic graph format for trained neural networks. **ONNX Runtime** executes `.onnx` graphs with graph-level optimizations (operator fusion, SIMD/AVX vectorization) on CPU (`CPUExecutionProvider`) without needing PyTorch or CUDA at inference time.

### 52. How did you prevent CSV formula injection in `AttendanceService.export_csv()`?
If a user's name or department starts with `=`, `+`, `-`, or `@`, opening the exported CSV in Excel can execute spreadsheet formulas. `_sanitize_csv_cell()` prefixes such leading characters with a single quote `'`, rendering them safely as literal text.

### 53. How did you prevent XSS (Cross-Site Scripting) in the frontend JS?
When `camera_ui.js` dynamically builds table rows or feed items from JSON API responses, every text field (`user_code`, `full_name`, `department`) is passed through `escapeHtml()` to convert `<`, `>`, `&`, `"`, and `'` into safe HTML entities before assigning `innerHTML`.

### 54. Why did we escape `%` and `_` in `DatabaseManager.get_attendance_records()`?
Even with parameterized `?` placeholders (which stop SQL injection), SQL's `LIKE` operator treats `%` and `_` as wildcards. Escaping them with `ESCAPE '\'` ensures searching for `%` matches literal `%` instead of dumping every row.

### 55. Why did we set `SESSION_COOKIE_HTTPONLY = True` and `SESSION_COOKIE_SAMESITE = "Lax"`?
`HttpOnly` prevents client-side JavaScript (`document.cookie`) from reading the Flask session cookie if XSS ever occurred. `SameSite="Lax"` mitigates Cross-Site Request Forgery (CSRF) by blocking cross-site `POST` requests from carrying the session cookie.

### 56. Explain how `TestConfig` and dependency injection allow testing APIs without a physical webcam.
`create_app(TestConfig, detector=_ApiStubDetector(), encoder=_ApiStubEncoder())` injects deterministic test doubles that tag synthetic frames via pixel values and use `:memory:` SQLite. This lets `pytest` verify auth guards, HTTP codes, duplicate prevention, and CSV export in seconds on CI or headless machines.

### 57. What bug did Stage 11 tests uncover in `/video_feed`, and how did you fix it?
Wrapping `/video_feed`'s generator in Flask's `stream_with_context()` caused a `LookupError` / `AssertionError: Popped wrong request context` when a client closed the stream before exhaustion, because `stream_with_context` held a stale `RequestContext` until garbage collection. Since `generate_mjpeg()` didn't access `request` or `session`, removing `stream_with_context()` eliminated the context leak.

### 58. Why did `/api/settings/threshold` need an explicit `isinstance(raw, bool)` guard?
In Python, `bool` subclasses `int`, so `float(True) == 1.0` and `0.0 < 1.0 <= 1.0` would silently pass range validation! Rejecting `bool` explicitly guarantees invalid JSON types like `{"threshold": true}` return `400 Bad Request`.

### 59. How does browser `getUserMedia()` work with `/api/recognize` compared to `/video_feed`?
In browser mode (`camera_ui.js`), the client captures frames locally via WebRTC `getUserMedia()`, draws them onto an offscreen canvas, and POSTs base64 JPEGs to `/api/recognize`, rendering bounding boxes on a transparent `<canvas>` overlay. In server mode (`/video_feed`), OpenCV reads the server-attached webcam and streams annotated MJPEG frames directly.

### 60. Why does `config.py` use `os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)`?
Hardcoding a secret key in Git compromises session integrity for everyone who clones the repo. Reading `FLASK_SECRET_KEY` from `.env`/environment keeps secrets out of version control while falling back to a cryptographically strong 256-bit random key in local dev.

---

## Part 3: Advanced Questions (Q61–Q80)

### 61. Explain ArcFace loss mathematically and why its additive angular margin outperforms standard Softmax.
Standard cross-entropy softmax uses $W_j^T x + b_j$, which separates classes linearly without enforcing compact intra-class angles. **ArcFace** normalizes $\|W_j\|_2 = 1$ and $\|x_i\|_2 = 1$ (so $W_j^T x_i = \cos\theta_j$), scales by hypersphere radius $s$, and adds angular margin $m$ to the ground-truth angle $\theta_{y_i}$:
$$L_{\text{ArcFace}} = -\frac{1}{N}\sum_{i=1}^N \log \frac{e^{s\cos(\theta_{y_i} + m)}}{e^{s\cos(\theta_{y_i} + m)} + \sum_{j \ne y_i} e^{s\cos(\theta_j)}}$$
Adding $+m$ directly on the angle $\theta$ on the hypersphere forces same-identity embeddings into tight cones and pushes different identities apart by at least margin $m$, directly aligning training geometry with cosine similarity at inference.

### 62. Why is `buffalo_sc` (`det_500m` + `w600k_mbf`) faster on CPU than `buffalo_l` (`det_10g` + `w600k_r50`), and what is the trade-off?
`buffalo_sc` uses **SCRFD-500M** (0.5 GFLOPs budget) and **MobileFaceNet** (depthwise separable convolutions, ~14.6 MB total zip), achieving `116.94 ms` mean latency (`~8.55 FPS`) on `640x480` CPU frames. `buffalo_l` uses a much deeper ResNet50 backbone (`w600k_r50.onnx`), offering stronger robustness on extreme pose/lighting at noticeably higher CPU latency and RAM.

### 63. Explain how 2D similarity transformation alignment (`norm_crop`) works mathematically.
Given 5 detected landmarks $P \in \mathbb{R}^{5\times 2}$ and fixed ArcFace reference coordinates $Q \in \mathbb{R}^{5\times 2}$ in a `112x112` frame, `estimate_norm()` solves least-squares for a 4-DOF similarity matrix $M$:
$$M = \begin{bmatrix} s\cos\alpha & -s\sin\alpha & t_x \\ s\sin\alpha & s\cos\alpha & t_y \end{bmatrix}$$
This aligns rotation ($\alpha$), uniform scale ($s$), and translation ($t_x, t_y$) without introducing perspective shear that could distort facial proportions.

### 64. How does `models/model_config.py` prevent loading duplicate ONNX Runtime sessions in memory?
`get_face_analysis()` implements a thread-safe (`threading.Lock`) cache keyed by `(model_pack, resolved_dir, det_thresh, det_size)` and specifies `allowed_modules=["detection", "recognition"]`. Both `FaceDetector` and `FaceEncoder` retrieve the same prepared `FaceAnalysis` object, skipping unused attribute models and saving RAM.

### 65. If the system scales from 50 users to 500,000 users, what breaks first in matching and how would you redesign it?
Currently `FaceRecognizer` loads all `N` embeddings into a `(N, 512)` NumPy matrix for exact $O(N \cdot D)$ linear scan (`~1 GB` RAM for 500k $\times$ 512 float32). At 500k+ identities, exact linear scan increases latency and memory pressure; we would move to an **Approximate Nearest Neighbor (ANN)** index such as **FAISS (`IndexHNSWFlat` or `IndexIVFPQ` with inner product)** or **PostgreSQL + `pgvector`**, while still verifying exact cosine similarity $\ge \tau$ on top-$k$ candidates.

### 66. What concurrency bottlenecks exist with SQLite and Flask's built-in development server?
1. Flask's `app.run()` is single-process and intended only for local development; production requires **Gunicorn** (Linux) or **Waitress** (Windows) behind Nginx.
2. SQLite allows many concurrent readers under WAL mode (`PRAGMA journal_mode = WAL`) but only **one writer at a time**. Under multi-worker processes, `FaceRecognizer`'s in-memory `_gallery_matrix` in Worker A would also go stale if Worker B registers a user — requiring Redis pub/sub or a shared vector DB in multi-worker deployments.

### 67. How would you add real-time multi-face tracking across frames to avoid re-running ArcFace 30 times/sec on stationary faces?
Pair SCRFD detection with a lightweight tracker (e.g., **IoU tracking / ByteTrack / Kalman filter**). Once a tracked face ID is recognized with high confidence across 2–3 frames, skip running `FaceEncoder` on that `track_id` for the next $K$ frames (or until IoU drops / face exits frame), cutting CPU load dramatically.

### 68. How would you evaluate and choose an optimal threshold $\tau$ scientifically?
Collect a consent-based labeled validation set with genuine pairs (same person across varying lighting/angles) and impostor pairs. Sweep $\tau \in [0.20, 0.80]$, plot the **ROC curve** (TPR vs. FPR) and **DET / FAR-vs-FRR curves**, find the **Equal Error Rate (EER)** where $\text{FAR} = \text{FRR}$, and then shift $\tau$ slightly higher if security (low FAR) outweighs convenience (low FRR) for your deployment policy.

### 69. Why does `FaceRecognizer.identify()` return `UNKNOWN` instead of top-1 nearest match, and how does "open-set" recognition differ from "closed-set" classification?
**Closed-set** classification assumes every probe belongs to one of the $N$ enrolled classes (e.g., standard softmax argmax always picks someone). Attendance is an **open-set** problem: unregistered visitors frequently walk past the camera. Therefore, an open-set recognizer must combine similarity ranking with a rejection threshold $\tau$ so unknown probes map to `UNKNOWN`.

### 70. How would you implement Presentation Attack Detection (Liveness Detection) in a future version?
Combine two layers:
1. **Passive texture/depth CNN:** A lightweight anti-spoofing classifier (e.g., MiniFASNet / Silent-Face-Anti-Spoofing) checking Moiré patterns, screen bezel reflections, and skin micro-texture, or hardware **RGB-D / IR** cameras.
2. **Active challenge-response:** Prompting randomized head yaw/blink sequences verified via 5-point/68-point landmark displacement over consecutive frames.

### 71. Explain a subtle memory/lifecycle bug you could hit with OpenCV `VideoCapture` in web apps and how `CameraManager` prevents it.
If a `/video_feed` client disconnects unexpectedly or an exception occurs mid-stream, an unreleased `VideoCapture` locks the Windows webcam hardware so subsequent registrations fail. Placing `cam.release()` inside `generate_mjpeg()`'s `finally:` block and using `__enter__`/`__exit__` guarantees OS handle release even on abrupt `GeneratorExit`.

### 72. Why did you compute `RegistrationService`'s sample consistency check against sample #1, and what is an edge case of that heuristic?
Comparing samples $2\dots N$ against sample #1 catches someone swapping in mid-capture in $O(N)$ time. An edge case is if sample #1 itself was blurry/occluded while samples 2–5 were clean; a more robust improvement is checking pairwise cosine similarity across all pairs (or against the median/medoid sample) and rejecting outliers.

### 73. Why does `app.py` enforce `MAX_CONTENT_LENGTH = 4 * 1024 * 1024` (4 MB)?
`/api/recognize` and `/api/users/register` accept base64 JSON image payloads. Without a payload size cap, a malicious or buggy client could send a 500 MB JSON body and exhaust server RAM (Denial of Service). Capping requests at 4 MB allows 5 compressed `640x480` JPEG frames comfortably while bounding memory per request.

### 74. How does `bytes_to_embedding()` protect against subtle schema/model-upgrade corruption?
Suppose you later switch `MODEL_PACK_NAME` from `buffalo_sc` to a 128-D model without migrating old 512-D rows. `bytes_to_embedding()` checks `vec.size != expected_dim` and validates finite non-zero norms via `l2_normalize()`, failing fast with an explicit `ValueError` instead of silently slicing vectors or producing garbage dot products.

### 75. Explain the trade-offs of storing embeddings as SQLite `BLOB` vs. JSON text vs. `.npy` files on disk.
- **`BLOB` (`float32` raw bytes):** `512 * 4 = 2,048` bytes per user, zero parsing overhead (`np.frombuffer`), and atomic `ON DELETE CASCADE` with the user row.
- **JSON array text:** ~3–4x larger and slow `json.loads` parsing.
- **Separate `.npy` files:** Easy to go out of sync with SQLite transactions (orphan files if a DB delete rolls back).

### 76. How can you optimize `FaceDetector` + `FaceEncoder` latency on a CPU-only laptop without changing models?
1. Downscale oversized 1080p/4K webcam frames to `640x480` before `det_model.detect()` (already configured in `Config`).
2. Load only `allowed_modules=["detection", "recognition"]` (skipping unused 3D landmark/gender/age ONNX graphs).
3. Avoid excessive polling in the browser (`1200 ms` auto-scan interval) and skip running recognition when no face is detected.

### 77. What happens if `det_thresh` is set too low (e.g., `0.15`) vs. too high (e.g., `0.95`)?
At `0.15`, SCRFD emits false-positive face boxes on shirts, posters, or shadows, wasting `FaceEncoder` CPU cycles on non-faces. At `0.95`, legitimate faces under mild side-lighting or slight blur get dropped before recognition even runs (high FRR). `0.60` balances precision and recall for indoor webcams.

### 78. Explain how `Tests` in `tests/` catch regressions across all layers without mocking away everything.
- **Unit math & DB tests (`test_database.py`, `test_recognition.py`, `test_evaluation.py`)** test real SQLite constraints, cascade deletes, `scrypt` hashing, and real `det_500m.onnx` + `w600k_mbf.onnx` ONNX inference.
- **Service & API integration tests (`test_registration.py`, `test_attendance.py`, `test_api.py`)** use deterministic detector/encoder test doubles so HTTP status codes, consent rules, `UNKNOWN` non-recording, deduplication, and CSV exports run fast and reliably even without a webcam.

### 79. How would you migrate this SQLite schema to PostgreSQL in production?
1. Replace `sqlite3` in `src/database.py` with `psycopg` / SQLAlchemy Core connection pooling.
2. Convert `INTEGER PRIMARY KEY AUTOINCREMENT` to `SERIAL`/`GENERATED ALWAYS AS IDENTITY`, `?` placeholders to `%s`, and `BLOB` to `BYTEA` (or `pgvector`'s `vector(512)` type).
3. Keep `UNIQUE(user_id, attendance_date)` and `ON DELETE CASCADE` identical — because standard relational SQL constraints port cleanly.

### 80. If an interviewer asks: *"What is the biggest weakness of your current system, and how would you fix it in v2?"* — what is the strongest honest answer?
*"Our biggest security gap is the lack of Presentation Attack Detection (liveness detection): a 2D RGB camera can be spoofed by holding up a photo or phone screen. In v2, I would integrate an ONNX passive anti-spoofing model (such as MiniFASNet) or a randomized blink/head-pose challenge before accepting any check-in, and pair it with FAISS/pgvector + Waitress/Gunicorn for multi-worker scalability."*
