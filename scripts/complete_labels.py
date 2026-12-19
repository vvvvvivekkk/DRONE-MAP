"""
Label completion: a teacher model fills in the classes a real dataset does
NOT annotate, so mixed training doesn't learn "trees are background".

    python scripts/complete_labels.py --real data/real/visdrone \\
        --teacher runs/skymap/teacher/weights/best.pt

Rules
  * Covered classes (from source.json): original human labels kept, teacher ignored.
  * Uncovered classes: teacher boxes with confidence >= threshold are added.
  * Originals are backed up to labels_orig/ on the first run; re-runs always
    start from the originals (idempotent).
  * Teacher boxes that heavily overlap a human box are dropped (the human
    label wins; prevents e.g. "rooftop_clutter" on a labelled car).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skymap.classes import CLASS_ID, CLASSES  # noqa: E402

DEFAULT_THRESH = {"person": 0.55, "vehicle": 0.5, "bird": 0.45, "drone": 0.45, "tree": 0.5,
                  "building": 0.5, "rooftop_clutter": 0.55, "power_line": 0.5, "safe_landing": 0.6}


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = a[3] * a[4] + b[3] * b[4] - inter
    return inter / u if u > 0 else 0.0


def _read(p: Path):
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            s = line.split()
            if len(s) >= 5:
                rows.append((int(s[0]), *(float(v) for v in s[1:5])))
    return rows


def complete(real: Path, teacher: str, imgsz: int = 960, device: str = "0", batch: int = 16,
             thresholds: dict | None = None, overlap_iou: float = 0.6,
             splits: tuple = ("train", "val")) -> dict:
    from ultralytics import YOLO

    src = json.loads((real / "source.json").read_text())
    covered = set(src.get("covered", []))
    uncovered = [c for c in CLASSES if c not in covered]
    if not uncovered:
        print(f"[complete] {real}: all classes covered, nothing to do.")
        return src
    th = {**DEFAULT_THRESH, **(thresholds or {})}
    min_conf = min(th[c] for c in uncovered)
    keep_ids = {CLASS_ID[c] for c in uncovered}

    labels, backup = real / "labels", real / "labels_orig"
    if not backup.exists():
        shutil.copytree(labels, backup)
        print(f"[complete] backed up original labels -> {backup}")

    model = YOLO(teacher)
    added: dict[str, int] = {c: 0 for c in uncovered}
    n = 0
    for split in splits:
        img_dir = real / "images" / split
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        if not imgs:
            continue
        print(f"[complete] {split}: {len(imgs)} images, teacher fills {uncovered}")
        # Pass the FOLDER, not a Python list: Ultralytics decodes a list of paths
        # into RAM all at once (OOM on big splits); a folder is read lazily.
        stream = model.predict(str(img_dir), imgsz=imgsz, conf=min_conf,
                               device=device, batch=batch, verbose=False, stream=True)
        for k, r in enumerate(stream, 1):
            ip = Path(r.path)
            human = _read(backup / split / f"{ip.stem}.txt")
            out = list(human)
            if r.boxes is not None and len(r.boxes):
                xywhn = r.boxes.xywhn.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy()
                for (xc, yc, w, h), c, cf in zip(xywhn, cls, conf):
                    if c not in keep_ids or cf < th[CLASSES[c]]:
                        continue
                    cand = (int(c), float(xc), float(yc), float(w), float(h))
                    if any(_iou(cand, hb) > overlap_iou for hb in human):
                        continue
                    out.append(cand)
                    added[CLASSES[c]] += 1
            with open(labels / split / f"{ip.stem}.txt", "w") as f:
                for c, xc, yc, w, h in out:
                    f.write(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
            del r
            n += 1
            if k % 250 == 0 or k == len(imgs):
                print(f"    {k}/{len(imgs)}", flush=True)

    src["completed"] = True
    src["completed_splits"] = list(splits)   # test is never completed: fair scores use human labels only
    src["completion"] = {"teacher": str(teacher), "thresholds": {c: th[c] for c in uncovered},
                         "added": added, "images": n}
    (real / "source.json").write_text(json.dumps(src, indent=2))
    print(f"[complete] done: {n} images, added {added}")
    return src


def main() -> None:
    p = argparse.ArgumentParser(description="Teacher-based label completion for real datasets")
    p.add_argument("--real", type=Path, nargs="+", required=True, help="One or more ingested real dataset folders")
    p.add_argument("--teacher", required=True, help="Teacher weights (.pt) trained on synthetic data")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--overlap-iou", type=float, default=0.6)
    p.add_argument("--splits", nargs="*", default=["train", "val"],
                   help="Which splits the teacher fills. v2 uses 'train' only so val/test stay human-labelled.")
    args = p.parse_args()
    for r in args.real:
        complete(r, args.teacher, args.imgsz, args.device, args.batch, overlap_iou=args.overlap_iou,
                 splits=tuple(args.splits))


if __name__ == "__main__":
    main()
