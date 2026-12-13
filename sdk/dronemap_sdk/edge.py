"""Edge mode — in-process ONNX inference for on-drone use (Jetson Orin, Nano)."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger("dronemap_sdk.edge")


class EdgeDetector:
    """
    In-process detector. Wraps the server-side runtime so customers get
    the same inference code path on their onboard compute.

    Requires `onnxruntime` or `onnxruntime-gpu` installed on the target.
    """

    def __init__(self, onnx_path: Union[str, Path], input_size: int = 640):
        from inference.runtime import DroneMapRuntime
        self._rt = DroneMapRuntime(
            weights_path=Path(onnx_path),
            input_size=input_size,
            version=f"edge-{Path(onnx_path).stem}",
        )

    def detect_bytes(
        self,
        image_bytes: bytes,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        hfov_deg: float = 70.0,
    ):
        b64 = base64.b64encode(image_bytes).decode("ascii")
        return self._rt.detect(
            image_base64=b64,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            hfov_deg=hfov_deg,
        )

    def detect_file(self, path: Union[str, Path], **kwargs):
        return self.detect_bytes(Path(path).read_bytes(), **kwargs)
