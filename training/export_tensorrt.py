"""
Export a trained YOLO model to a TensorRT engine for Jetson Orin / RTX inference.

TensorRT gives 2-4x speedup over ONNX Runtime CUDA on NVIDIA hardware.
On Jetson Orin Nano, FP16 TensorRT is how you get YOLO11n above 30 FPS.

Usage:
    python training/export_tensorrt.py --weights runs/.../best.pt --imgsz 640 --fp16
    python training/export_tensorrt.py --weights .../best.pt --imgsz 640 --int8 --calib_dir data/sample

Requires:
    - CUDA + TensorRT installed (bundled with JetPack on Jetson)
    - ultralytics (>=8.3) handles the actual conversion via ONNX -> TRT
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger("dronemap.export_trt")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOLO weights to TensorRT engine.")
    p.add_argument("--weights", type=Path, required=True, help=".pt or .onnx weights")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--fp16", action="store_true", default=True,
                   help="FP16 precision (strongly recommended on Jetson Orin).")
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--int8", action="store_true",
                   help="INT8 precision (needs calibration data). 2x faster than FP16.")
    p.add_argument("--calib-dir", type=Path,
                   help="Calibration images directory (required for --int8).")
    p.add_argument("--workspace_gb", type=float, default=4.0,
                   help="Max TensorRT builder workspace size in GiB.")
    p.add_argument("--dynamic", action="store_true",
                   help="Allow dynamic batch dimension at inference.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    if args.int8 and (not args.calib_dir or not args.calib_dir.is_dir()):
        raise SystemExit("--int8 requires --calib-dir pointing at calibration images.")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics not installed. `pip install ultralytics`")

    model = YOLO(str(args.weights))
    logger.info("Exporting %s → TensorRT (fp16=%s int8=%s dynamic=%s)",
                args.weights, args.fp16, args.int8, args.dynamic)
    out = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=args.fp16 and not args.int8,
        int8=args.int8,
        data=str(args.calib_dir) if args.int8 else None,
        workspace=args.workspace_gb,
        dynamic=args.dynamic,
        simplify=True,
    )
    logger.info("Saved TensorRT engine: %s", out)


if __name__ == "__main__":
    main()
