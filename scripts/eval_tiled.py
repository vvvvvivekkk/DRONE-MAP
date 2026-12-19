"""
Does tiled inference help on tiny birds/drones? Scores normal vs tiled
inference with the same AP50 evaluator, human labels only.

    python scripts/eval_tiled.py --weights runs/dronemap/v2_final/weights/best.pt
    python scripts/eval_tiled.py --weights best.pt --max-images 150 --device cpu
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skymap.classes import CLASSES  # noqa: E402
from skymap.tiled import _pred, ap50, tiled_predict  # noqa: E402


def load_gt(lp: Path, W: int, H: int) -> np.ndarray:
    rows = []
    if lp.exists():
        for l in lp.read_text().split("\n"):
            s = l.split()
            if len(s) == 5:
                c, x, y, w, h = int(s[0]), *map(float, s[1:])
                rows.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return np.array(rows).reshape(-1, 5)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--sources", nargs="*", default=["aot", "dut_antiuav"])
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--max-images", type=int, default=400)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    rep = {"weights": a.weights, "imgsz": a.imgsz, "tile": a.tile, "sources": {}}
    for src in a.sources:
        d = ROOT / "data" / "real" / src
        cov = json.loads((d / "source.json").read_text())["covered"]
        cls_ids = [CLASSES.index(c) for c in cov]
        imgs = sorted((d / "images" / "test").glob("*.jpg"))
        if a.max_images and len(imgs) > a.max_images:
            imgs = sorted(random.Random(0).sample(imgs, a.max_images))
        P0, P1, G, t0s, t1s = [], [], [], [], []
        for ip in imgs:
            im = cv2.imread(str(ip))
            H, W = im.shape[:2]
            G.append(load_gt(d / "labels" / "test" / (ip.stem + ".txt"), W, H))
            t = time.time(); P0.append(_pred(model, im, a.imgsz, 0.01, a.device, cls_ids)); t0s.append(time.time() - t)
            t = time.time(); P1.append(tiled_predict(model, im, a.imgsz, a.tile, 0.2, 0.01, a.device, cls_ids)); t1s.append(time.time() - t)
        res = {}
        for c, k in zip(cov, cls_ids):
            res[c] = {"normal_ap50": round(ap50(P0, G, k), 4), "tiled_ap50": round(ap50(P1, G, k), 4)}
        rep["sources"][src] = {"images": len(imgs), "classes": res,
                               "ms_normal": round(1000 * float(np.mean(t0s)), 1),
                               "ms_tiled": round(1000 * float(np.mean(t1s)), 1)}
        print(f"[tiled] {src}: {res}  ({rep['sources'][src]['ms_normal']} ms -> {rep['sources'][src]['ms_tiled']} ms)",
              flush=True)
    out = Path(a.out or ROOT / "runs" / "eval_tiled" / (Path(a.weights).parent.parent.name + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
