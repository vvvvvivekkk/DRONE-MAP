"""
Evaluate a trained drone-map model on a real-world benchmark.

Prints synthetic-val vs. real metrics side-by-side so the sim-to-real gap
is one grep away. Writes a JSON report in the model's run dir.

Usage:
    python training/evaluate.py \\
        --weights runs/dronemap/dronemap_run/weights/best.pt \\
        --real benchmarks/real_v1/dataset.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ultralytics import YOLO

logger = logging.getLogger("dronemap.eval")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate drone-map model on real data.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--synthetic", type=str, default="training/dataset.yaml",
                   help="Synthetic val config (same as training).")
    p.add_argument("--real", type=str, required=True,
                   help="Real benchmark dataset YAML (points at real images+labels).")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="0")
    return p.parse_args()


def _summarize(metrics) -> dict[str, float]:
    return {
        "mAP50":      float(metrics.box.map50),
        "mAP50_95":   float(metrics.box.map),
        "precision":  float(metrics.box.mp),
        "recall":     float(metrics.box.mr),
    }


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Weights file not found: {args.weights}")

    logger.info("Loading model: %s", args.weights)
    model = YOLO(str(args.weights))

    logger.info("--- Synthetic val ---")
    syn_m = model.val(data=args.synthetic, imgsz=args.imgsz, device=args.device, plots=False)
    syn = _summarize(syn_m)

    logger.info("--- Real val ---")
    real_m = model.val(data=args.real, imgsz=args.imgsz, device=args.device, plots=True)
    real = _summarize(real_m)

    gap = {
        "mAP50_gap":    syn["mAP50"]    - real["mAP50"],
        "mAP50_95_gap": syn["mAP50_95"] - real["mAP50_95"],
    }

    report = {
        "weights": str(args.weights),
        "synthetic": syn,
        "real": real,
        "sim2real": gap,
    }

    out_path = args.weights.parent / "benchmark_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    logger.info("Report written to %s", out_path)


if __name__ == "__main__":
    main()
