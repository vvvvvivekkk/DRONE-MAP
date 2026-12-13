"""
ONNX Runtime wrapper around the trained drone-map model.

Loads once per process, letterboxes the frame, runs the model, decodes
either output layout Ultralytics can export:
  * raw   (1, 4+nc, N)  — default export; we apply per-class NMS here
  * nms   (1, M, 6)     — export with nms=True: [x1, y1, x2, y2, conf, cls]
and maps boxes back to ORIGINAL image coordinates (undoing letterbox pad).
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

import math

from .schemas import CLASS_ORDER, BoundingBox, Detection, DetectionClass

logger = logging.getLogger("dronemap.runtime")

# Class index -> enum (YOLO class ids follow skymap.classes.CLASSES order).
_CLASSES = dict(enumerate(CLASS_ORDER))

# Typical physical size (m) for monocular range estimates.
_TYPICAL_SIZE_M = {"person": 1.7, "vehicle": 4.0, "bird": 0.7, "drone": 0.9, "tree": 6.0,
                   "building": 12.0, "rooftop_clutter": 1.2, "power_line": 30.0, "safe_landing": 3.0}


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Plain numpy NMS. boxes (N,4) xyxy."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        ious = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[ious <= iou]
    return keep


@dataclass
class ModelMeta:
    version: str
    weights_path: Path
    input_size: int


class DroneMapRuntime:
    """Wraps an ONNX model for drone-view detection."""

    def __init__(
        self,
        weights_path: Path,
        input_size: int = 640,
        version: str = "dev",
        prefer_tensorrt: bool = False,
        require_gpu: bool = False,
    ):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "onnxruntime not installed. `pip install onnxruntime-gpu` (GPU) "
                "or `onnxruntime` (CPU-only dev)."
            ) from e

        self.meta = ModelMeta(version=version, weights_path=weights_path, input_size=input_size)
        available = ort.get_available_providers()

        # Priority order: TensorRT > CUDA > CPU. User can force via env.
        import os
        env_order = os.getenv("DRONEMAP_ORT_PROVIDERS")
        if env_order:
            priority = [p.strip() for p in env_order.split(",") if p.strip()]
        elif prefer_tensorrt:
            priority = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            priority = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        preferred = [p for p in priority if p in available]

        if require_gpu and "CUDAExecutionProvider" not in preferred:
            raise RuntimeError(
                f"GPU required but CUDAExecutionProvider not available. "
                f"Providers found: {available}. Install `onnxruntime-gpu` and ensure "
                "the NVIDIA driver + CUDA runtime are present."
            )
        if "CUDAExecutionProvider" not in preferred:
            logger.warning(
                "Running on CPU — install `onnxruntime-gpu` for production latency."
            )

        logger.info("ONNX providers available: %s. Using: %s", available, preferred)

        # Per-provider options: cuDNN benchmark on, graph optimization full.
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provider_options = []
        for p in preferred:
            if p == "CUDAExecutionProvider":
                provider_options.append({"cudnn_conv_algo_search": "EXHAUSTIVE",
                                          "do_copy_in_default_stream": True})
            elif p == "TensorrtExecutionProvider":
                provider_options.append({"trt_fp16_enable": True,
                                          "trt_engine_cache_enable": True,
                                          "trt_engine_cache_path": ".trt_cache"})
            else:
                provider_options.append({})

        self._session = ort.InferenceSession(
            str(weights_path),
            sess_options=sess_opts,
            providers=preferred,
            provider_options=provider_options,
        )
        self._input_name = self._session.get_inputs()[0].name

    # -----------------------------------------------------------------
    def _preprocess(self, image: Image.Image):
        """Letterbox to input_size, normalize to [0,1], NCHW float32.
        Returns (tensor, (orig_w, orig_h), scale, (pad_x, pad_y))."""
        size = self.meta.input_size
        orig_w, orig_h = image.size
        scale = min(size / orig_w, size / orig_h)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)[None, ...]
        return arr, (orig_w, orig_h), scale, (pad_x, pad_y)

    # -----------------------------------------------------------------
    def decode(self, raw: np.ndarray, conf_th: float, iou_th: float, scale: float,
               pad: tuple[int, int], orig: tuple[int, int], hfov_deg: float = 70.0) -> list[Detection]:
        """Model output -> Detections in original-image normalized coords."""
        orig_w, orig_h = orig
        pad_x, pad_y = pad
        a = np.asarray(raw)
        if a.ndim == 3:
            a = a[0]
        nc = len(_CLASSES)
        if a.shape[-1] == 6 and a.shape[0] != 4 + nc:
            # NMS'd layout: [x1, y1, x2, y2, conf, cls]
            boxes = a[:, :4].astype(np.float32)
            scores = a[:, 4].astype(np.float32)
            cls_ids = a[:, 5].astype(int)
            m = scores >= conf_th
            boxes, scores, cls_ids = boxes[m], scores[m], cls_ids[m]
        else:
            # Raw layout: (4+nc, N) with cx, cy, w, h + per-class scores.
            if a.shape[0] != 4 + nc and a.shape[1] == 4 + nc:
                a = a.T
            cxcywh = a[:4].T
            cls_scores = a[4:4 + nc].T
            cls_ids = cls_scores.argmax(1)
            scores = cls_scores.max(1)
            m = scores >= conf_th
            cxcywh, scores, cls_ids = cxcywh[m], scores[m], cls_ids[m]
            boxes = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                              cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1)
            keep: list[int] = []
            for c in np.unique(cls_ids):
                idx = np.nonzero(cls_ids == c)[0]
                keep.extend(idx[k] for k in _nms(boxes[idx], scores[idx], iou_th))
            keep_arr = np.asarray(sorted(keep), dtype=int)
            boxes, scores, cls_ids = boxes[keep_arr], scores[keep_arr], cls_ids[keep_arr]

        fx = (orig_w / 2) / math.tan(math.radians(hfov_deg) / 2)
        out: list[Detection] = []
        for (x1, y1, x2, y2), sc, ci in zip(boxes, scores, cls_ids):
            cls = _CLASSES.get(int(ci))
            if cls is None:
                continue
            # Undo letterbox -> original pixels.
            x1 = (x1 - pad_x) / scale; x2 = (x2 - pad_x) / scale
            y1 = (y1 - pad_y) / scale; y2 = (y2 - pad_y) / scale
            x1, x2 = max(0.0, x1), min(float(orig_w), x2)
            y1, y2 = max(0.0, y1), min(float(orig_h), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            size_px = max(x2 - x1, y2 - y1)
            rng = fx * _TYPICAL_SIZE_M.get(cls.value, 1.0) / size_px
            out.append(Detection(
                cls=cls, confidence=float(min(1.0, sc)),
                bbox=BoundingBox(x_center=float((x1 + x2) / 2 / orig_w), y_center=float((y1 + y2) / 2 / orig_h),
                                 width=float(min(1.0, (x2 - x1) / orig_w)), height=float(min(1.0, (y2 - y1) / orig_h))),
                range_m=round(float(rng), 1),
            ))
        return out

    # -----------------------------------------------------------------
    def detect(
        self,
        image_base64: str,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        hfov_deg: float = 70.0,
    ) -> tuple[list[Detection], float, tuple[int, int]]:
        """Run detection on one frame. Returns (detections, inference_ms, (w, h))."""
        image = Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("RGB")
        tensor, orig, scale, pad = self._preprocess(image)
        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: tensor})
        inference_ms = (time.perf_counter() - t0) * 1000
        dets = self.decode(outputs[0], confidence_threshold, iou_threshold, scale, pad, orig, hfov_deg)
        return dets, inference_ms, orig
