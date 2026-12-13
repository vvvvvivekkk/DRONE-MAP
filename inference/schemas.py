"""Request / response schemas for the drone-map inference API (9-class SkyMap model)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DetectionClass(str, Enum):
    """Must match skymap.classes.CLASSES order (the YOLO class ids)."""
    PERSON = "person"
    VEHICLE = "vehicle"
    BIRD = "bird"
    DRONE = "drone"
    TREE = "tree"
    BUILDING = "building"
    ROOFTOP_CLUTTER = "rooftop_clutter"
    POWER_LINE = "power_line"
    SAFE_LANDING = "safe_landing"


CLASS_ORDER: list[DetectionClass] = list(DetectionClass)
AIRBORNE = {DetectionClass.BIRD, DetectionClass.DRONE}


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
    range_m: Optional[float] = Field(default=None, description="Monocular range estimate from box size")


class DetectRequest(BaseModel):
    """
    One frame for inference.
    `image_base64` is raw PNG or JPEG bytes, base64-encoded.
    """
    image_base64: str
    altitude_m: Optional[float] = Field(default=None, ge=0.0)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    hfov_deg: float = Field(default=70.0, gt=0.0, lt=180.0)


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
