"""Request / response schemas for the drone-map inference API."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DetectionClass(str, Enum):
    SAFE_LANDING = "safe_landing"
    OBSTACLE = "obstacle"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in normalized image coords (0..1)."""
    x_center: float = Field(ge=0.0, le=1.0)
    y_center: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)


class Detection(BaseModel):
    cls: DetectionClass
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox


class DetectRequest(BaseModel):
    """
    One frame for inference.
    `image_base64` is raw PNG or JPEG bytes, base64-encoded.
    """
    image_base64: str
    altitude_m: Optional[float] = Field(default=None, ge=0.0)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class DetectResponse(BaseModel):
    detections: list[Detection]
    inference_ms: float
    model_version: str
    image_width: int
    image_height: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class ModelInfo(BaseModel):
    version: str
    task: str
    classes: list[str]
    input_size: int


class ModelsResponse(BaseModel):
    active: Optional[ModelInfo]
    available: list[ModelInfo]
