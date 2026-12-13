"""
Export a trained YOLO model to ONNX (and optionally TensorRT) for edge deploy.

Usage:
    python training/export_onnx.py --weights runs/dronemap/.../best.pt --imgsz 640
    python training/export_onnx.py --weights ... --format engine  # TensorRT on Jetson
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

logger = logging.getLogger("dronemap.export")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export drone-map model for edge inference.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--format", type=str, default="onnx",
                   choices=["onnx", "engine", "openvino", "coreml"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true",
                   help="FP16 export (recommended on Jetson Orin).")
    p.add_argument("--opset", type=int, default=12)
    p.add_argument("--simplify", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    model = YOLO(str(args.weights))
    logger.info(
        "Exporting %s -> %s (imgsz=%d, half=%s)",
        args.weights, args.format, args.imgsz, args.half,
    )
    path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        opset=args.opset,
        simplify=args.simplify,
    )
    logger.info("Exported artifact: %s", path)


if __name__ == "__main__":
    main()
