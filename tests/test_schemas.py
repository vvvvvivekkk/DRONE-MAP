"""Smoke tests for the API Pydantic schemas."""

import pytest
from pydantic import ValidationError

from inference.schemas import (
    BoundingBox,
    Detection,
    DetectionClass,
    DetectRequest,
    DetectResponse,
)


def test_bbox_valid() -> None:
    bb = BoundingBox(x_center=0.5, y_center=0.5, width=0.1, height=0.1)
    assert bb.x_center == 0.5


def test_bbox_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x_center=1.5, y_center=0.5, width=0.1, height=0.1)


def test_bbox_rejects_zero_width() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x_center=0.5, y_center=0.5, width=0.0, height=0.1)


def test_detection_enum() -> None:
    d = Detection(
        cls=DetectionClass.SAFE_LANDING,
        confidence=0.9,
        bbox=BoundingBox(x_center=0.5, y_center=0.5, width=0.1, height=0.1),
    )
    assert d.cls == DetectionClass.SAFE_LANDING


def test_detect_request_defaults() -> None:
    req = DetectRequest(image_base64="abc")
    assert req.confidence_threshold == 0.25
    assert req.iou_threshold == 0.5
    assert req.altitude_m is None


def test_detect_request_rejects_bad_threshold() -> None:
    with pytest.raises(ValidationError):
        DetectRequest(image_base64="abc", confidence_threshold=1.5)


def test_detect_response_shape() -> None:
    resp = DetectResponse(
        detections=[],
        inference_ms=12.3,
        model_version="v0.1.0",
        image_width=640,
        image_height=640,
    )
    assert resp.inference_ms == 12.3
