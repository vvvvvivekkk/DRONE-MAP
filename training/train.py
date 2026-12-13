"""
YOLO training loop for drone-map perception.

Trains a landing-zone + obstacle detector on synthetic data, optionally with
real images mixed in. Logs to Weights & Biases when `WANDB_API_KEY` is set.

Usage:
    python training/train.py --data training/dataset.yaml --epochs 100 --model yolo11n.pt
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from ultralytics import YOLO

logger = logging.getLogger("dronemap.train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train drone-map perception model.")
    p.add_argument("--data", type=str, default="training/dataset.yaml")
    p.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base checkpoint. yolo11n=fastest, yolo11s=stronger, yolo11m=slower.",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0", help="`0` for CUDA:0, `cpu` for CPU.")
    p.add_argument("--name", type=str, default="dronemap_run")
    p.add_argument("--patience", type=int, default=30, help="Early-stop patience in epochs.")
    p.add_argument("--project", type=str, default="runs/dronemap")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if os.getenv("WANDB_API_KEY"):
        try:
            import wandb  # noqa: F401
            logger.info("W&B API key detected — experiment will be logged to wandb.")
        except ImportError:
            logger.warning("WANDB_API_KEY set but `wandb` is not installed. Skipping.")

    logger.info("Base model: %s", args.model)
    model = YOLO(args.model)

    logger.info(
        "Training | data=%s epochs=%d imgsz=%d batch=%d device=%s",
        args.data, args.epochs, args.imgsz, args.batch, args.device,
    )
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        project=args.project,
        patience=args.patience,
        save=True,
        plots=True,
        exist_ok=False,
        verbose=True,
    )

    logger.info("Training complete. Save dir: %s", results.save_dir)
    best = Path(results.save_dir) / "weights" / "best.pt"
    logger.info("Best weights: %s", best)


if __name__ == "__main__":
    main()
