"""Shared InsightFace model loader and configuration.

Loads ONNX detection (SCRFD) and recognition (ArcFace) sessions once per
configuration tuple and caches them in memory so face_detection.py and
face_encoding.py do not duplicate model weights in RAM.
"""

import threading
from pathlib import Path
from typing import Any

from insightface.app import FaceAnalysis

from config import Config


_MODEL_CACHE: dict[tuple[Any, ...], FaceAnalysis] = {}
_CACHE_LOCK = threading.Lock()


def get_face_analysis(
    model_pack: str = Config.MODEL_PACK_NAME,
    models_dir: Path | str = Config.MODELS_DIR,
    det_thresh: float = Config.DETECTION_CONFIDENCE_THRESHOLD,
    det_size: tuple[int, int] = Config.DETECTION_INPUT_SIZE,
) -> FaceAnalysis:
    """Return a cached, prepared InsightFace FaceAnalysis instance on CPU."""
    resolved_dir = Path(models_dir).resolve()
    cache_key = (model_pack, str(resolved_dir), float(det_thresh), tuple(det_size))

    with _CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            resolved_dir.mkdir(parents=True, exist_ok=True)
            app = FaceAnalysis(
                name=model_pack,
                root=str(resolved_dir),
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            # ctx_id=-1 selects CPU execution
            app.prepare(ctx_id=-1, det_thresh=float(det_thresh), det_size=tuple(det_size))
            _MODEL_CACHE[cache_key] = app
        return _MODEL_CACHE[cache_key]
