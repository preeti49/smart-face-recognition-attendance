# Model Configuration & Pretrained Model Reference

## 1. Active Model Pack: `buffalo_sc` (InsightFace)

This project runs **pretrained ONNX models** via **ONNX Runtime (`CPUExecutionProvider`)**, managed by [models/model_config.py](file:///d:/Users/DELL/Downloads/Face-Detection/models/model_config.py). Model weights are downloaded locally into `models/models/<pack_name>/` (excluded from Git via `.gitignore`).

| Component | Model File | Architecture | Input Shape | Output |
| :--- | :--- | :--- | :--- | :--- |
| **Face Detector** | `det_500m.onnx` | SCRFD-500M (Sample & Computation Redistribution for Face Detection) | `(640, 640)` BGR | Bounding boxes `[x1, y1, x2, y2, score]` + 5 facial landmarks |
| **Face Embedder** | `w600k_mbf.onnx` | MobileFaceNet trained with **ArcFace** loss on WebFace600K | `(112, 112)` aligned face | `[1, 512]` float32 embedding vector |

## 2. Optional Higher-Capacity Pack: `buffalo_l`

To switch to ResNet50 ArcFace (`w600k_r50.onnx`) + SCRFD-10GF (`det_10g.onnx`) for higher capacity at higher CPU latency, set in `.env`:

```env
MODEL_PACK_NAME=buffalo_l
```

## 3. Observed CPU Computational Profile

Measured on the local development machine (Windows 11, 12 logical CPU cores, 15.69 GB RAM, `CUDA: False`) using `python -m src.evaluation --benchmark` on `640x480` frames with `buffalo_sc`:
- **Mean frame time:** `116.94 ms`
- **Min / Max frame time:** `101.27 ms` / `140.61 ms`
- **Estimated throughput:** `8.55 FPS`

## 4. Operational Limitations
1. **No Liveness / Anti-Spoofing:** 2D RGB embeddings cannot distinguish a live face from a high-resolution photo or phone screen replay attack.
2. **Pose & Occlusion Sensitivity:** Severe profile angles (> 45°), heavy masks, or motion blur degrade landmark alignment and cosine similarity.
3. **No Custom Training:** Models are used strictly for inference; threshold tuning (`RECOGNITION_SIMILARITY_THRESHOLD`) should be validated per deployment environment.
