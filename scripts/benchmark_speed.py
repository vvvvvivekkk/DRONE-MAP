"""
How fast is the detector? (the number every "real-time" question needs)

    python scripts/benchmark_speed.py --weights runs/dronemap/v2_final/weights/best.pt

Times the model in each format this machine supports — PyTorch FP32, PyTorch
FP16, ONNX, and TensorRT FP16 (NVIDIA only; tried, skipped if it can't be
installed) — at 640 and 800 px. Reports milliseconds per frame and FPS
(frames per second). 15+ FPS is the usual bar for collision avoidance.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def bench(model, imgsz: int, device, half: bool, n: int) -> float:
    img = (np.random.default_rng(0).random((1080, 1920, 3)) * 255).astype(np.uint8)
    for _ in range(10):
        model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        model.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--sizes", nargs="*", type=int, default=[640, 800])
    p.add_argument("--device", default="0")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--no-trt", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from ultralytics import YOLO
    gpu = a.device != "cpu"
    rows = []
    for sz in a.sizes:
        cands = [("pytorch_fp32", a.weights, False)]
        if gpu:
            cands.append(("pytorch_fp16", a.weights, True))
        try:
            onnx = YOLO(a.weights).export(format="onnx", imgsz=sz, simplify=True, verbose=False)
            cands.append(("onnx", onnx, False))
        except Exception as e:
            print(f"[speed] onnx export failed: {e}")
        if gpu and not a.no_trt:
            try:
                eng = YOLO(a.weights).export(format="engine", imgsz=sz, half=True, device=a.device, verbose=False)
                cands.append(("tensorrt_fp16", eng, True))
            except Exception as e:
                print(f"[speed] TensorRT not available here ({type(e).__name__}); skipped")
        for name, w, half in cands:
            try:
                ms = bench(YOLO(w, task="detect"), sz, a.device, half, a.n)
                rows.append({"format": name, "imgsz": sz, "ms": round(ms, 1), "fps": round(1000 / ms, 1)})
                print(f"[speed] {name:14s} {sz}px  {ms:6.1f} ms  {1000 / ms:6.1f} FPS", flush=True)
            except Exception as e:
                print(f"[speed] {name} {sz}px failed: {e}")
    try:
        import torch
        dev_name = torch.cuda.get_device_name(0) if gpu and torch.cuda.is_available() else "cpu"
    except Exception:
        dev_name = "unknown"
    rep = {"weights": a.weights, "device": dev_name, "note": "end-to-end per frame incl. pre/post-processing, 1920x1080 input",
           "results": rows}
    out = Path(a.out or ROOT / "runs" / "speed" / (Path(a.weights).parent.parent.name + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
