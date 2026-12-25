# Machine Learning & Computer Vision Algorithms

This document explains every step of the computer vision pipeline implemented in `src/camera.py`, `src/face_detection.py`, `src/face_encoding.py`, `src/face_recognition.py`, `src/registration.py`, and `src/evaluation.py`.

---

## 1. Face Detection vs. Face Recognition

| Concept | Question Answered | Module | Output |
| :--- | :--- | :--- | :--- |
| **Face Detection** | *"Where are all the faces in this frame?"* | `src/face_detection.py` | Bounding boxes `(x1, y1, x2, y2)`, confidence scores, and 5 facial keypoints |
| **Face Recognition** | *"Which registered identity (or `UNKNOWN`) is inside each box?"* | `src/face_encoding.py` + `src/face_recognition.py` | `512-D` unit embedding compared against stored gallery vectors |

Separating detection from recognition lets the system support multiple faces in a single frame, reject non-faces early, and benchmark or swap models independently.

---

## 2. Why Embeddings Are Used Instead of Raw Image Comparison

Comparing raw pixel arrays (e.g., pixel-wise MSE or SSIM) fails in real-world attendance systems because:
1. **High Sensitivity to Nuisance Factors:** A slight 5-pixel shift, head tilt, or room brightness change drastically alters pixel intensities even for the same person.
2. **Curse of Dimensionality:** A `112x112x3` RGB crop has `37,632` raw pixel dimensions dominated by background and lighting rather than identity geometry.
3. **Semantic Metric Space:** A deep CNN trained with **ArcFace** maps facial geometry into a compact **512-dimensional embedding** where vectors of the same person cluster tightly by angle on a unit hypersphere, regardless of minor lighting/expression changes.
4. **Storage & Privacy:** Storing one `512 x 4 = 2,048` byte `float32` vector per user avoids saving raw face photographs on disk.

---

## 3. End-to-End 8-Step Pipeline

### Step 1: Image Acquisition (`src/camera.py`, `static/js/camera_ui.js`)
- Server OpenCV mode uses `CameraManager` (`cv2.VideoCapture` with `CAP_DSHOW` on Windows) inside a `threading.Lock`.
- Browser mode uses WebRTC `getUserMedia()` + HTML5 canvas capture, decoded purely in memory via `decode_base64_frame()` (`cv2.imdecode`).

### Step 2: Face Detection & Low-Light Enhancement (`src/face_detection.py`)
1. **Low-Light Check (`enhance_low_light`):** Converts BGR to **LAB** color space and computes mean lightness $L$. If $\bar{L} < 75.0$, **CLAHE** (`clipLimit=2.0, tileGridSize=(8,8)`) enhances local contrast on the $L$ channel only (preserving skin chroma $A, B$).
2. **SCRFD Inference (`det_500m.onnx`):** Detects multiple faces at `(640, 640)` input scale, returning bounding boxes and **5 facial landmarks**: left eye, right eye, nose tip, left mouth corner, right mouth corner.
3. **Filtering:** Rejects detections below `DETECTION_CONFIDENCE_THRESHOLD` (`0.60`) or smaller than `MIN_FACE_SIZE_PX` (`60` px) so blurry distant faces do not corrupt matching.

### Step 3: Face Cropping & Landmark Alignment (`align_face` in `src/face_encoding.py`)
- Uses the 5 landmarks to compute a **2D similarity transform** (rotation, uniform scale, translation) mapping the detected eyes/nose/mouth onto ArcFace's canonical `112x112` reference template (`insightface.utils.face_align.norm_crop(..., mode="arcface")` via `cv2.warpAffine`).
- *Why this matters:* Without alignment, head tilt shifts facial features into different receptive fields of the CNN and lowers similarity scores.

### Step 4: Face Preprocessing (Inside `ArcFaceONNX.get_feat`)
- Converts BGR crop to RGB (`swapRB=True`), scales pixel intensities via `(pixel - 127.5) / 127.5` into `[-1.0, 1.0]`, and arranges into NCHW tensor `(1, 3, 112, 112)` (`float32`).

### Step 5: Face Embedding Extraction (`w600k_mbf.onnx` + `l2_normalize`)
- Runs MobileFaceNet (ArcFace-trained) via ONNX Runtime CPU to produce a raw 512-D feature vector $v \in \mathbb{R}^{512}$.
- Applies **$L_2$ normalization**:
  $$\hat{v} = \frac{v}{\|v\|_2} = \frac{v}{\sqrt{\sum_{i=1}^{512} v_i^2}}$$
- During **user registration** (`src/registration.py`), 5 validated single-face frames are checked for sample consistency ($\cos(\hat{v}_1, \hat{v}_k) \ge 0.50$), averaged, and re-normalized to unit length:
  $$\hat{v}_{\text{template}} = \frac{\frac{1}{N}\sum_{k=1}^{N} \hat{v}_k}{\left\|\frac{1}{N}\sum_{k=1}^{N} \hat{v}_k\right\|_2}$$

### Step 6: Similarity Calculation (`src/face_recognition.py`)
- **Cosine Similarity:** Measures the cosine of the angle $\theta$ between probe $\hat{p}$ and enrolled template $\hat{g}_i$:
  $$\text{sim}(\hat{p}, \hat{g}_i) = \cos(\theta) = \frac{p \cdot g_i}{\|p\|_2 \|g_i\|_2} = \hat{p} \cdot \hat{g}_i \in [-1, 1]$$
- Because all vectors are pre-normalized, matching a probe against all $N$ enrolled users is one vectorized matrix-vector product: `similarities = gallery_matrix @ probe`.
- **Relation to Euclidean Distance:** For unit vectors ($\|\hat{a}\|_2 = \|\hat{b}\|_2 = 1$):
  $$\|\hat{a} - \hat{b}\|_2^2 = \|\hat{a}\|_2^2 + \|\hat{b}\|_2^2 - 2(\hat{a} \cdot \hat{b}) = 2(1 - \cos\theta)$$
  Therefore, ranking by highest cosine similarity is mathematically identical to ranking by smallest Euclidean distance on the unit hypersphere.

### Step 7: Threshold-Based Recognition & FAR/FRR Trade-off
- Let $\tau$ (`RECOGNITION_SIMILARITY_THRESHOLD`, default `0.45`) be the decision threshold and $s^* = \max_i (\hat{g}_i \cdot \hat{p})$:
  - If $s^* \ge \tau$: accept identity $i^* = \arg\max_i (\hat{g}_i \cdot \hat{p})$.
  - If $s^* < \tau$: reject as **`UNKNOWN`**.
- **Threshold Selection Trade-off:**
  - **Higher $\tau$** (e.g., `0.60`): lowers **False Acceptance Rate (FAR)** (stricter security against impostors) but increases **False Rejection Rate (FRR)** (enrolled users rejected under poor lighting/angle).
  - **Lower $\tau$** (e.g., `0.35`): lowers FRR (fewer missed check-ins) but raises FAR (higher risk of misidentifying a stranger).

### Step 8: Unknown Face Handling (Fail-Closed Policy)
- An empty gallery or any similarity strictly below $\tau$ returns `RecognitionResult(matched=False, label="UNKNOWN", user_id=None)`.
- `AttendanceService.mark_from_recognition()` refuses to insert any database row when `matched` is `False`.

---

## 4. ArcFace Intuition (Why Pretrained ArcFace Works So Well)
Standard softmax cross-entropy separates classes linearly in feature space, but features near decision boundaries can still overlap. **ArcFace** (Additive Angular Margin Loss) normalizes both weights and embeddings onto a hypersphere of radius $s$ and adds an angular margin penalty $m$ to the target class angle $\theta_{y_i}$:
$$L = -\log \frac{e^{s \cos(\theta_{y_i} + m)}}{e^{s \cos(\theta_{y_i} + m)} + \sum_{j \ne y_i} e^{s \cos(\theta_j)}}$$
Forcing $\theta_{y_i} + m$ to remain small creates compact intra-class clusters and wide angular gaps between different identities — directly matching cosine-similarity inference at deployment time.

---

## 5. Model Evaluation Procedure (Consent-Based Protocol)

We do **not** report fabricated accuracy numbers. To measure real-world accuracy on your target environment:
1. Collect a **separate test dataset** from **consent-based participants** across varied lighting (bright, indoor dim, backlit) and head poses (frontal, ±20° yaw/pitch), plus **unregistered impostor faces** (`UNKNOWN`).
2. Organize into:
   ```text
   test_dataset/
     enrolled/<USER_CODE>__<Name>/*.jpg
     probes/<USER_CODE>/*.jpg
     probes/UNKNOWN/*.jpg
   ```
3. Run:
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluation --dataset path\to\test_dataset --threshold 0.45
   ```
4. Inspect two distinct metric groups:
   - **Detection Rate:** `faces_detected / total_probe_images` (measures SCRFD's ability to locate faces).
   - **Recognition Metrics:** **Precision**, **Recall**, **FAR**, **FRR**, and **avg_ms per frame** (measures ArcFace + threshold performance on detected faces).
