"""
Mock inference backend — zero-GPU, zero-model, deterministic detector.

Purpose: let the API, SDK, and end-to-end demo run without a trained ONNX
file, so new engineers / reviewers can validate the full loop in 2 minutes.

How it "detects":
  - Loads the image
  - Runs a simple colour heuristic: large bluish blobs -> obstacle (water tanks),
    large flat-tone patches of similar colour -> safe_landing.
  - Returns real-shaped Detection objects at real inference latency (~5ms/image).

This is NOT a model. It is a stand-in that produces plausible, deterministic
outputs so integration tests are useful.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .schemas import BoundingBox, Detection, DetectionClass

logger = logging.getLogger("dronemap.mock_runtime")


@dataclass
class ModelMeta:
    version: str
    weights_path: Path
    input_size: int


class MockDroneMapRuntime:
    """Drop-in replacement for DroneMapRuntime with no model dependency."""

    def __init__(self, weights_path: Path | None = None, input_size: int = 640, version: str = "mock-v0"):
        self.meta = ModelMeta(
            version=version,
            weights_path=weights_path or Path("mock://no-model"),
            input_size=input_size,
        )
        logger.warning("MOCK RUNTIME ACTIVE — predictions are heuristic, not from a model.")

    def detect(
        self,
        image_base64: str,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        hfov_deg: float = 70.0,
    ) -> tuple[list[Detection], float, tuple[int, int]]:
        img_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.array(image)
        H, W = arr.shape[:2]

        t0 = time.perf_counter()

        # --- Heuristic 1: "rooftop_clutter" = dark blue blobs (water tanks) ------
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        blue_mask = (b > 90) & (b > r + 20) & (b > g + 20) & (r < 100)
        obstacle_boxes = _mask_to_boxes(blue_mask, min_area=200, max_boxes=12)

        # --- Heuristic 2: "safe_landing" = large rooftop-colored patches --
        # Approx. rooftops = warm beige/terracotta (r > g > b, moderate brightness)
        safe_mask = (r > 100) & (r > b + 15) & (r > g - 20) & (g > b - 10) & (r < 230)
        # Erode by not picking tiny strips.
        safe_boxes = _mask_to_boxes(safe_mask, min_area=1500, max_boxes=8)

        inference_ms = (time.perf_counter() - t0) * 1000

        detections: list[Detection] = []
        for (x1, y1, x2, y2), score in safe_boxes:
            if score < confidence_threshold:
                continue
            detections.append(Detection(
                cls=DetectionClass.SAFE_LANDING,
                confidence=score,
                bbox=BoundingBox(
                    x_center=(x1 + x2) / 2 / W,
                    y_center=(y1 + y2) / 2 / H,
                    width=(x2 - x1) / W,
                    height=(y2 - y1) / H,
                ),
            ))
        for (x1, y1, x2, y2), score in obstacle_boxes:
            if score < confidence_threshold:
                continue
            detections.append(Detection(
                cls=DetectionClass.ROOFTOP_CLUTTER,
                confidence=score,
                bbox=BoundingBox(
                    x_center=(x1 + x2) / 2 / W,
                    y_center=(y1 + y2) / 2 / H,
                    width=(x2 - x1) / W,
                    height=(y2 - y1) / H,
                ),
            ))
        return detections, inference_ms, (W, H)


# -----------------------------------------------------------------------
# Connected-components bbox extractor (no scipy — stdlib only)
# -----------------------------------------------------------------------
def _mask_to_boxes(
    mask: np.ndarray,
    min_area: int = 100,
    max_boxes: int = 20,
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Return list of (x1, y1, x2, y2), confidence."""
    H, W = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[tuple[int, int, int, int], float]] = []

    # Simple flood-fill (iterative BFS) on True pixels.
    # Downsample to keep this O(fast).
    step = max(1, min(W, H) // 300)
    for ys in range(0, H, step):
        for xs in range(0, W, step):
            if not mask[ys, xs] or visited[ys, xs]:
                continue
            stack = [(ys, xs)]
            min_x, min_y, max_x, max_y = xs, ys, xs, ys
            pixels = 0
            while stack:
                y, x = stack.pop()
                if y < 0 or y >= H or x < 0 or x >= W:
                    continue
                if visited[y, x] or not mask[y, x]:
                    continue
                visited[y, x] = True
                pixels += 1
                if x < min_x: min_x = x
                if x > max_x: max_x = x
                if y < min_y: min_y = y
                if y > max_y: max_y = y
                stack.extend([(y + step, x), (y - step, x), (y, x + step), (y, x - step)])
            area = max(1, (max_x - min_x) * (max_y - min_y))
            if area < min_area:
                continue
            # Confidence = "how full is the bbox" x 0.9 + 0.1
            fill = pixels * (step ** 2) / area
            score = min(0.95, 0.2 + 0.7 * fill)
            boxes.append(((min_x, min_y, max_x, max_y), float(score)))
            if len(boxes) >= max_boxes:
                return boxes
    return boxes
