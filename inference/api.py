"""
FastAPI inference service for drone-map perception.

Endpoints:
    POST /v1/detect         — single-frame detection
    GET  /v1/health         — liveness + readiness probe
    GET  /v1/models         — list available model versions
    GET  /metrics           — Prometheus metrics

Config via environment:
    DRONEMAP_WEIGHTS   path to .onnx file (default: /models/latest.onnx)
    DRONEMAP_VERSION   semver string (default: dev)
    DRONEMAP_INPUT_SIZE  default 640
    DRONEMAP_LOG_LEVEL default INFO
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .runtime import DroneMapRuntime
from .mock_runtime import MockDroneMapRuntime
from .schemas import (
    CLASS_ORDER,
    DetectRequest,
    DetectResponse,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
)

# ----- Config --------------------------------------------------------
WEIGHTS = Path(os.getenv("DRONEMAP_WEIGHTS", "/models/latest.onnx"))
VERSION = os.getenv("DRONEMAP_VERSION", "dev")
INPUT_SIZE = int(os.getenv("DRONEMAP_INPUT_SIZE", "640"))
LOG_LEVEL = os.getenv("DRONEMAP_LOG_LEVEL", "INFO").upper()
REQUIRE_GPU = os.getenv("DRONEMAP_REQUIRE_GPU", "0").lower() in ("1", "true", "yes")
PREFER_TRT = os.getenv("DRONEMAP_PREFER_TENSORRT", "0").lower() in ("1", "true", "yes")
MOCK_MODE = os.getenv("DRONEMAP_MOCK", "0").lower() in ("1", "true", "yes")

logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("dronemap.api")


# ----- Lifespan (model load on startup) -----------------------------
_state: dict = {"runtime": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MOCK_MODE:
        logger.warning("DRONEMAP_MOCK=1 — serving heuristic mock detector (no model).")
        _state["runtime"] = MockDroneMapRuntime(weights_path=WEIGHTS, input_size=INPUT_SIZE, version=f"mock-{VERSION}")
    elif WEIGHTS.exists():
        logger.info("Loading model from %s (v=%s)", WEIGHTS, VERSION)
        _state["runtime"] = DroneMapRuntime(
            weights_path=WEIGHTS,
            input_size=INPUT_SIZE,
            version=VERSION,
            prefer_tensorrt=PREFER_TRT,
            require_gpu=REQUIRE_GPU,
        )
        logger.info("Model ready.")
    else:
        logger.warning(
            "No weights file at %s — API will start but /v1/detect will 503. "
            "Set DRONEMAP_MOCK=1 for mock mode, or mount a model via DRONEMAP_WEIGHTS.",
            WEIGHTS,
        )
    yield
    # No teardown needed for ORT.


app = FastAPI(
    title="drone-map Inference API",
    description="9-class perception (people, vehicles, birds, drones, structures, landing zones) for delivery drones.",
    version=VERSION,
    lifespan=lifespan,
)

# CORS — tighten before prod!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----- Endpoints -----------------------------------------------------
@app.get("/v1/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    rt = _state["runtime"]
    return HealthResponse(
        status="ok" if rt else "degraded",
        model_loaded=rt is not None,
        model_version=rt.meta.version if rt else None,
    )


@app.get("/v1/models", response_model=ModelsResponse, tags=["ops"])
def list_models() -> ModelsResponse:
    rt = _state["runtime"]
    if rt is None:
        return ModelsResponse(active=None, available=[])
    info = ModelInfo(
        version=rt.meta.version,
        task="detect",
        classes=[c.value for c in CLASS_ORDER],
        input_size=rt.meta.input_size,
    )
    return ModelsResponse(active=info, available=[info])


@app.post("/v1/detect", response_model=DetectResponse, tags=["inference"])
def detect(req: DetectRequest) -> DetectResponse:
    rt: DroneMapRuntime | None = _state["runtime"]
    if rt is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        detections, inference_ms, (w, h) = rt.detect(
            image_base64=req.image_base64,
            confidence_threshold=req.confidence_threshold,
            iou_threshold=req.iou_threshold,
            hfov_deg=req.hfov_deg,
        )
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=400, detail=f"Inference failed: {e}")

    return DetectResponse(
        detections=detections,
        inference_ms=inference_ms,
        model_version=rt.meta.version,
        image_width=w,
        image_height=h,
    )


# --- Prometheus metrics (opt-in) ------------------------------------
try:
    from prometheus_fastapi_instrumentator import Instrumentator

    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
except ImportError:
    logger.info("prometheus_fastapi_instrumentator not installed; /metrics disabled.")
