"""Cloud client — HTTP calls to the hosted drone-map API."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import httpx

logger = logging.getLogger("dronemap_sdk.client")


@dataclass
class BBox:
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass
class Detection:
    cls: str
    confidence: float
    bbox: BBox
    range_m: Optional[float] = None


@dataclass
class DetectResult:
    detections: list[Detection]
    inference_ms: float
    model_version: str
    image_width: int
    image_height: int

    @property
    def safe_zones(self) -> list[Detection]:
        return [d for d in self.detections if d.cls == "safe_landing"]

    @property
    def obstacles(self) -> list[Detection]:
        """Everything that is not a landing zone."""
        return [d for d in self.detections if d.cls != "safe_landing"]

    @property
    def airborne(self) -> list[Detection]:
        """Birds and other drones — collision hazards in cruise."""
        return [d for d in self.detections if d.cls in ("bird", "drone")]

    def by_class(self, cls: str) -> list[Detection]:
        return [d for d in self.detections if d.cls == cls]


class Client:
    """
    Thin synchronous client for the drone-map cloud API.

    Prefer `EdgeDetector` for on-drone use — cloud latency (~200 ms RTT)
    is incompatible with tight approach windows.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.dronemap.ai",
        timeout_s: float = 5.0,
    ):
        self._base = base_url.rstrip("/")
        headers = {"User-Agent": "dronemap-sdk/0.1.0"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(headers=headers, timeout=timeout_s)

    # ---------- public ----------
    def detect_bytes(
        self,
        image_bytes: bytes,
        altitude_m: Optional[float] = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.5,
    ) -> DetectResult:
        payload = {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "altitude_m": altitude_m,
            "confidence_threshold": confidence_threshold,
            "iou_threshold": iou_threshold,
        }
        resp = self._client.post(f"{self._base}/v1/detect", json=payload)
        resp.raise_for_status()
        return self._parse(resp.json())

    def detect_file(self, path: Union[str, Path], **kwargs) -> DetectResult:
        return self.detect_bytes(Path(path).read_bytes(), **kwargs)

    def health(self) -> dict:
        resp = self._client.get(f"{self._base}/v1/health")
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    # ---------- internals ----------
    @staticmethod
    def _parse(body: dict) -> DetectResult:
        dets = [
            Detection(
                cls=d["cls"],
                confidence=d["confidence"],
                bbox=BBox(**d["bbox"]),
                range_m=d.get("range_m"),
            )
            for d in body.get("detections", [])
        ]
        return DetectResult(
            detections=dets,
            inference_ms=body["inference_ms"],
            model_version=body["model_version"],
            image_width=body["image_width"],
            image_height=body["image_height"],
        )
