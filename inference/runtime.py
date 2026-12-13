"""
ONNX Runtime wrapper around the trained drone-map model.

Loads once per process, runs synchronous detection, applies NMS, returns
detections in the normalized schema.

Deliberately minimal: production-grade NMS lives in ultralytics; here we
assume the ONNX export already includes it (YOLOv8/11 exports do by default
when `simplify=True`).
"""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .schemas import BoundingBox, Detection, DetectionClass

logger = logging.getLogger("dronemap.runtime")

# Class index -> enum
_CLASSES = {0: DetectionClass.SAFE_LANDING, 1: DetectionClass.OBSTACLE}


@dataclass
class ModelMeta:
    version: str
    weights_path: Path
    input_size: int


class DroneMapRuntime:
    """Wraps an ONNX model for drone-view detection."""

    def __init__(self, weights_path: Path, input_size: int = 640, version: str = "dev"):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "onnxruntime not installed. `pip install onnxruntime` (CPU) "
                "or `onnxruntime-gpu` (GPU)."
            ) from e

        self.meta = ModelMeta(version=version, weights_path=weights_path, input_size=input_size)
        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
        logger.info("ONNX providers available: %s. Using: %s", providers, preferred)
        self._session = ort.InferenceSession(str(weights_path), providers=preferred)
        self._input_name = self._session.get_inputs()[0].name

    # -----------------------------------------------------------------
    def _preprocess(self, image: Image.Image) -> tuple[np.ndarray, tuple[int, int]]:
        """Letterbox to input_size, normalize to [0,1], CHW, float32."""
        size = self.meta.input_size
        orig_w, orig_h = image.size
        scale = min(size / orig_w, size / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        arr = np.array(canvas, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)[None, ...]  # NCHW
        return arr, (orig_w, orig_h)

    # -----------------------------------------------------------------
    def detect(
        self,
        image_base64: str,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
    ) -> tuple[list[Detection], float, tuple[int, int]]:
        """Run detection on one frame. Returns (detections, inference_ms, (w, h))."""
        img_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        tensor, (orig_w, orig_h) = self._preprocess(image)

        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: tensor})
        inference_ms = (time.perf_counter() - t0) * 1000

        # Ultralytics ONNX output shape: (1, 4+nc, N) with N candidates.
        # Post-processing: here we assume the export already applied NMS via
        # the `nms=True` export flag. If you exported without NMS, add it here.
        raw = outputs[0]
        detections: list[Detection] = []

        if raw.ndim == 3 and raw.shape[0] == 1:
            # Shape (1, M, 6) = [x1, y1, x2, y2, conf, cls] when nms=True
            preds = raw[0]
            for row in preds:
                if row.shape[0] < 6:
                    continue
                conf = float(row[4])
                if conf < confidence_threshold:
                    continue
                cls_idx = int(row[5])
                cls = _CLASSES.get(cls_idx)
                if cls is None:
                    continue
                # Box is in input_size pixel coords; normalize to 0..1
                x1, y1, x2, y2 = (row[0], row[1], row[2], row[3])
                size = self.meta.input_size
                bbox = BoundingBox(
                    x_center=float((x1 + x2) / 2 / size),
                    y_center=float((y1 + y2) / 2 / size),
                    width=float((x2 - x1) / size),
                    height=float((y2 - y1) / size),
                )
                detections.append(Detection(cls=cls, confidence=conf, bbox=bbox))

        return detections, inference_ms, (orig_w, orig_h)
