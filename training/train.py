"""
YOLO training loop for drone-map perception.

Trains the 9-class SkyMap detector (people, vehicles, birds, drones, trees, buildings, clutter, power lines, safe landing) on synthetic data, optionally with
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


def _assert_gpu(device: str) -> None:
    """Hard-fail early if GPU is requested but unavailable — don't silently fall back to CPU."""
    if device == "cpu":
        return
    try:
        import torch
    except ImportError:
        raise SystemExit("torch not installed. `pip install -r requirements-gpu.txt`")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available but --device != cpu. "
            "Run `python scripts/check_gpu.py` to diagnose, or pass --device cpu."
        )
    # Log device details
    try:
        idx = int(device.split(":")[-1]) if ":" in device else int(device)
    except ValueError:
        idx = 0
    name = torch.cuda.get_device_name(idx)
    mem_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
    logger.info("GPU %d: %s (%.1f GiB)", idx, name, mem_gb)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train drone-map perception model (GPU-first).")
    p.add_argument("--data", type=str, default="training/dataset.yaml")
    p.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base checkpoint. yolo11n=fastest, yolo11s=stronger, yolo11m=slower.",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1,
                   help="Batch size. -1 = auto-pick for your GPU VRAM (recommended).")
    p.add_argument("--device", type=str, default="0",
                   help="CUDA device index (`0`), multi-GPU (`0,1`), or `cpu`.")
    p.add_argument("--name", type=str, default="dronemap_run")
    p.add_argument("--patience", type=int, default=30, help="Early-stop patience in epochs.")
    p.add_argument("--project", type=str, default="runs/dronemap")
    p.add_argument("--amp", dest="amp", action="store_true", default=True,
                   help="Mixed precision (default on; disables with --no-amp).")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--cache", type=str, default="ram", choices=["ram", "disk", "False"],
                   help="Cache dataset in RAM (fastest), disk, or off. Defaults to RAM.")
    p.add_argument("--workers", type=int, default=8, help="Data loader workers.")
    p.add_argument("--fresh", action="store_true",
                   help="Start from round 1 even if an unfinished run can be resumed.")
    p.add_argument("--allow-cpu", action="store_true",
                   help="Allow CPU training without failing (not recommended).")
    return p.parse_args()


def _resumable(args: argparse.Namespace) -> Path | None:
    """Return last.pt of an unfinished run with the SAME settings, else None.

    Lets training happen in intervals: stop any time (close the window), start
    again later, and it continues from the last finished round. A checkpoint is
    only reused when data, image size and number of rounds match, and it was
    written after the dataset was last rebuilt, so stale runs are never resumed.
    """
    run_dir = Path(args.project) / args.name
    last = run_dir / "weights" / "last.pt"
    if args.fresh or not last.exists() or (run_dir / "confusion_matrix.png").exists():
        return None
    try:
        import torch
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as e:  # unreadable / half-written checkpoint
        logger.warning("Cannot read %s (%s); starting fresh.", last, e)
        return None
    ta = ckpt.get("train_args") or {}
    same = (
        Path(str(ta.get("data", ""))).resolve() == Path(args.data).resolve()
        and int(ta.get("imgsz", -1)) == int(args.imgsz)
        and int(ta.get("epochs", -1)) == int(args.epochs)
    )
    newer = last.stat().st_mtime > Path(args.data).stat().st_mtime
    unfinished = int(ckpt.get("epoch", -1)) >= 0
    if same and newer and unfinished:
        logger.info("Resuming unfinished run from %s (round %d of %d done).",
                    last, int(ckpt["epoch"]) + 1, int(args.epochs))
        return last
    return None


def main() -> None:
    args = parse_args()

    if not args.allow_cpu:
        _assert_gpu(args.device)

    if os.getenv("WANDB_API_KEY"):
        try:
            import wandb  # noqa: F401
            logger.info("W&B API key detected — experiment will be logged to wandb.")
        except ImportError:
            logger.warning("WANDB_API_KEY set but `wandb` is not installed. Skipping.")

    resume_from = _resumable(args)
    if resume_from is not None:
        results = YOLO(str(resume_from)).train(resume=True)
        logger.info("Training complete. Save dir: %s", results.save_dir)
        return

    logger.info("Base model: %s", args.model)
    model = YOLO(args.model)

    cache_arg = False if args.cache == "False" else args.cache
    logger.info(
        "Training | data=%s epochs=%d imgsz=%d batch=%s device=%s amp=%s cache=%s workers=%d",
        args.data, args.epochs, args.imgsz, args.batch, args.device, args.amp, cache_arg, args.workers,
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
        amp=args.amp,
        cache=cache_arg,
        workers=args.workers,
        save=True,
        plots=True,
        exist_ok=True,  # re-running a stage reuses its folder (the pipeline looks there)
        verbose=True,
    )

    logger.info("Training complete. Save dir: %s", results.save_dir)
    best = Path(results.save_dir) / "weights" / "best.pt"
    logger.info("Best weights: %s", best)


if __name__ == "__main__":
    main()
