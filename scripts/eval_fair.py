"""
Fair evaluation: score a model only against HUMAN labels.

Each real dataset labels only some classes (its "covered" list in
source.json). We score every test set separately and keep only the AP of the
classes humans labelled there. Nothing the teacher model wrote is used, so the
model is never marked against its own teacher's answers.

    python scripts/eval_fair.py --weights runs/dronemap/final/weights/best.pt
    python scripts/eval_fair.py --weights best.pt --sources visdrone_test aot --max-images 300 --device cpu

Writes a JSON report (default runs/eval_fair/<weights-name>.json) and prints a table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skymap.classes import CLASSES  # noqa: E402

DEFAULT_SOURCES = ["visdrone_test", "visdrone_mot", "dut_antiuav", "aot", "ttpla"]


def test_sets(real_root: Path, names: list[str]) -> list[tuple[str, Path, list[str]]]:
    out = []
    for n in names:
        d = real_root / n
        if not (d / "images" / "test").is_dir() or not (d / "source.json").exists():
            print(f"[eval] skip {n}: no test split at {d}")
            continue
        cov = json.loads((d / "source.json").read_text())["covered"]
        out.append((n, d, cov))
    return out


def evaluate(weights: str, sources, imgsz: int, device: str, batch: int, max_images: int,
             seed: int = 0) -> dict:
    from ultralytics import YOLO
    model = YOLO(weights)
    rep = {"weights": str(weights), "imgsz": imgsz, "sources": {}}
    tmp = Path(tempfile.mkdtemp(prefix="evalfair_"))
    for name, d, covered in sources:
        imgs = sorted((d / "images" / "test").glob("*.jpg"))
        if max_images and len(imgs) > max_images:
            imgs = sorted(random.Random(seed).sample(imgs, max_images))
        lst = tmp / f"{name}.txt"
        lst.write_text("\n".join(p.resolve().as_posix() for p in imgs))
        yml = tmp / f"{name}.yaml"
        yml.write_text(f"path: {d.resolve().as_posix()}\ntrain: {lst.as_posix()}\nval: {lst.as_posix()}\n"
                       "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
        m = model.val(data=str(yml), imgsz=imgsz, batch=batch, device=device, conf=0.001, iou=0.6,
                      plots=False, verbose=False, workers=0, project=str(tmp), name=name, exist_ok=True)
        idx = list(m.box.ap_class_index)
        per = {}
        for c in covered:
            k = CLASSES.index(c)
            if k in idx:
                j = idx.index(k)
                per[c] = {"ap50": round(float(m.box.ap50[j]), 4), "ap50_95": round(float(m.box.ap[j]), 4)}
        rep["sources"][name] = {"images": len(imgs), "covered": covered, "classes": per,
                                "speed_ms": {k: round(v, 2) for k, v in m.speed.items()}}
        print(f"[eval] {name:14s} {len(imgs):5d} imgs  " +
              "  ".join(f"{c} {v['ap50']:.3f}" for c, v in per.items()))
    # per class: average over the test sets where humans labelled it
    agg = defaultdict(list)
    for s in rep["sources"].values():
        for c, v in s["classes"].items():
            agg[c].append(v["ap50"])
    rep["per_class_ap50"] = {c: round(sum(v) / len(v), 4) for c, v in agg.items()}
    pv = [v for c, v in rep["per_class_ap50"].items() if c in ("person", "vehicle")]
    rep["fair_map50_person_vehicle"] = round(sum(pv) / len(pv), 4) if pv else None
    allv = list(rep["per_class_ap50"].values())
    rep["fair_map50_all_tested"] = round(sum(allv) / len(allv), 4) if allv else None
    return rep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    p.add_argument("--real", default=str(ROOT / "data" / "real"))
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-images", type=int, default=0, help="Sample at most N test images per set (0 = all)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rep = evaluate(a.weights, test_sets(Path(a.real), a.sources), a.imgsz, a.device, a.batch, a.max_images)
    out = Path(a.out or ROOT / "runs" / "eval_fair" / (Path(a.weights).parent.parent.name + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print("\nFair AP50 per class (human labels only):")
    for c, v in rep["per_class_ap50"].items():
        print(f"  {c:16s} {v:.3f}")
    print(f"  people+vehicles mAP50: {rep['fair_map50_person_vehicle']}")
    print(f"  all tested classes  : {rep['fair_map50_all_tested']}")
    print(f"[eval] report -> {out}")


if __name__ == "__main__":
    main()
