"""
drone-map SDK — customer-facing Python client.

Two usage modes:
    1. Cloud mode  — HTTP calls to our hosted API.
    2. Edge mode   — in-process ONNX runtime on the customer's compute.

Quick start (cloud):

    from dronemap_sdk import Client
    client = Client(api_key="...", base_url="https://api.dronemap.ai")
    result = client.detect_file("frame.jpg")
    for d in result.detections:
        print(d.cls, d.confidence, d.bbox)

Quick start (edge):

    from dronemap_sdk import EdgeDetector
    det = EdgeDetector(onnx_path="model.onnx")
    detections, latency = det.detect_file("frame.jpg")
"""

from .client import Client
from .edge import EdgeDetector

__all__ = ["Client", "EdgeDetector"]
__version__ = "0.1.0"
