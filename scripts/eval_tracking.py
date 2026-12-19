"""
Tracking on real drone video: run detector + ByteTrack over the VisDrone-MOT
sequences and score it against the human track labels.

    python scripts/eval_tracking.py --weights runs/dronemap/v2_final/weights/best.pt
    python scripts/eval_tracking.py --weights best.pt --max-frames 120 --device cpu   # quick

Scores (standard MOTChallenge metrics, via the motmetrics package):
  MOTA  overall tracking accuracy (misses + false alarms + identity switches)
  IDF1  how consistently each real object keeps the same track id
  IDsw  identity switches (lower is better)
Only person and vehicle are scored (the classes humans labelled here).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skymap.classes import CLASSES  # noqa: E402

SCORED = [CLASSES.index("person"), CLASSES.index("vehicle")]


def load_gt(path: Path):
    gt = defaultdict(list)
    for line in path.read_text().splitlines():
        fr, tid, x, y, w, h, _, c, _ = line.split(",")
        if int(c) in SCORED:
            gt[int(fr)].append((int(tid) * 10 + int(c), float(x), float(y), float(w), float(h)))
    return gt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default=str(ROOT / "data" / "real" / "visdrone_mot"))
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.2)
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if not hasattr(np, "asfarray"):        # motmetrics still calls this; removed in NumPy 2
        np.asfarray = lambda x, dtype=float: np.asarray(x, dtype=dtype)
    try:
        import motmetrics as mm
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "motmetrics"])
        import motmetrics as mm
    from ultralytics import YOLO

    data = Path(a.data)
    seqs = json.loads((data / "source.json").read_text())["sequences"]
    accs, names, fps = [], [], []
    for sid in seqs:
        frames = sorted((data / "images" / "test").glob(f"{sid}_*.jpg"))
        if a.max_frames:
            frames = frames[:a.max_frames]
        if not frames:
            continue
        gt = load_gt(data / "mot_gt" / f"{sid}.txt")
        model = YOLO(a.weights)              # fresh tracker state per sequence
        acc = mm.MOTAccumulator(auto_id=False)
        ms = []
        for fp in frames:
            fr = int(fp.stem.rsplit("_", 1)[1])
            r = model.track(str(fp), persist=True, imgsz=a.imgsz, conf=a.conf, tracker=a.tracker,
                            device=a.device, verbose=False, classes=SCORED)[0]
            ms.append(sum(r.speed.values()))
            hyp_ids, hyp_boxes = [], []
            if r.boxes.id is not None:
                for tid, c, xyxy in zip(r.boxes.id.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist()):
                    x1, y1, x2, y2 = xyxy
                    hyp_ids.append(int(tid) * 10 + int(c))
                    hyp_boxes.append((x1, y1, x2 - x1, y2 - y1))
            g = gt.get(fr, [])
            gt_ids = [t[0] for t in g]
            gt_boxes = [t[1:] for t in g]
            dist = mm.distances.iou_matrix(np.array(gt_boxes).reshape(-1, 4), np.array(hyp_boxes).reshape(-1, 4),
                                           max_iou=0.5)
            acc.update(gt_ids, hyp_ids, dist, frameid=fr)
        accs.append(acc); names.append(sid); fps.append(1000.0 / max(np.mean(ms), 1e-3))
        print(f"[track] {sid}: {len(frames)} frames, {fps[-1]:.1f} FPS", flush=True)
    mh = mm.metrics.create()
    summ = mh.compute_many(accs, names=names, metrics=["mota", "idf1", "num_switches", "precision", "recall"],
                           generate_overall=True)
    print(mm.io.render_summary(summ, namemap=mm.io.motchallenge_metric_names))
    ov = summ.loc["OVERALL"]
    rep = {"weights": a.weights, "tracker": a.tracker, "imgsz": a.imgsz, "sequences": names,
           "MOTA": round(float(ov["mota"]), 4), "IDF1": round(float(ov["idf1"]), 4),
           "ID_switches": int(ov["num_switches"]), "precision": round(float(ov["precision"]), 4),
           "recall": round(float(ov["recall"]), 4), "mean_fps": round(float(np.mean(fps)), 1)}
    out = Path(a.out or ROOT / "runs" / "eval_tracking" / (Path(a.weights).parent.parent.name + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
