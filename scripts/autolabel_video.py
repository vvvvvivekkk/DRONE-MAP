"""
Auto-label your own drone videos (Tello, DJI, phone-on-a-stick...).

    python scripts/autolabel_video.py --videos D:/videos/tello \\
        --teacher runs/skymap/final/weights/best.pt --out data/real/own_tello

1. Extracts every Nth frame (near-duplicates skipped).
2. The model pre-labels ALL 9 classes.
3. You review/correct in CVAT or Label Studio (both import YOLO format), then
   flip `"reviewed": true` in source.json and the set counts as real data.

Pre-labels are a starting point, not ground truth — never train on
unreviewed auto-labels as if they were human labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skymap.datasets import DATASETS  # noqa: E402
from skymap.datasets.common import Writer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Extract frames from your videos and pre-label them")
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--every-n", type=int, default=15)
    p.add_argument("--val-frac", type=float, default=0.2, help="Hold out whole videos for validation")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    spec = DATASETS["own_video"]
    w = Writer(args.out, spec.title, [], spec.license, spec.homepage)
    spec.convert(args.videos, w, every_n=args.every_n, val_frac=args.val_frac)
    w.finish({"sources": [str(args.videos)], "reviewed": False})
    print(f"[autolabel] frames: {w.n_images}")

    from complete_labels import complete  # same folder
    complete(args.out, args.teacher, device=args.device,
             thresholds={c: 0.35 for c in ("person", "vehicle", "bird", "drone", "tree", "building",
                                           "rooftop_clutter", "power_line", "safe_landing")})
    meta = json.loads((args.out / "source.json").read_text())
    meta["reviewed"] = False
    (args.out / "source.json").write_text(json.dumps(meta, indent=2))
    print(f"[autolabel] Pre-labelled set at {args.out}. Review it in CVAT / Label Studio (YOLO 1.1 import), "
          f"then set \"reviewed\": true in source.json.")


if __name__ == "__main__":
    main()
