"""
Download and convert the real, HUMAN-labelled drone datasets that need no
account or drone of our own.

    python scripts/fetch_real.py all            # everything below
    python scripts/fetch_real.py dut_antiuav    # drones (ground-to-air), 10k images
    python scripts/fetch_real.py ttpla          # power lines + pylons, 1.1k 4K images
    python scripts/fetch_real.py aot            # birds + drones seen from an aircraft (subset)
    python scripts/fetch_real.py visdrone_mot   # drone VIDEO with track IDs (test only)
    python scripts/fetch_real.py visdrone_test  # VisDrone-DET val, human labels only (test)

Every output folder (data/real/<name>) has images/{train,val,test} and a
source.json listing the classes the humans labelled ("covered"). The test
split is never touched by the teacher (complete_labels.py), so scores on it
are fair: they are only computed for covered classes (scripts/eval_fair.py).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skymap.classes import CLASSES  # noqa: E402
from skymap.datasets import converters as C  # noqa: E402
from skymap.datasets.common import Writer, xyxy_px_to_yolo  # noqa: E402

CACHE = ROOT / "data" / "_downloads"
OUT = ROOT / "data" / "real"
CID = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------- helpers
def _bucket(key: str) -> float:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _gdrive(file_id: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
    import gdown
    print(f"  downloading {dest.name} from Google Drive")
    gdown.download(id=file_id, output=str(dest), quiet=False)
    return dest


def _http(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)
    return dest


def _unzip(zp: Path, to: Path) -> Path:
    mark = to / f".ok_{zp.stem}"
    if not mark.exists():
        print(f"  extracting {zp.name}")
        with zipfile.ZipFile(zp) as z:
            z.extractall(to)
        mark.write_text("ok")
    return to


def _fresh(name: str) -> Path:
    out = OUT / name
    if out.exists():
        shutil.rmtree(out)
    return out


# ---------------------------------------------------------------- DUT Anti-UAV
DUT_IDS = {"train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",
           "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",
           "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0"}


def dut_antiuav() -> dict:
    w = Writer(_fresh("dut_antiuav"), "DUT Anti-UAV (detection)", ["drone"],
               "Research use (see github.com/wangdongdut/DUT-Anti-UAV)",
               "https://github.com/wangdongdut/DUT-Anti-UAV")
    for split, fid in DUT_IDS.items():
        src = _unzip(_gdrive(fid, CACHE / f"dut_{split}.zip"), CACHE / f"dut_{split}")
        for xp in sorted(src.rglob("*.xml")):
            root = ET.parse(xp).getroot()
            fname = root.findtext("filename") or xp.stem + ".jpg"
            ip = xp.parent.parent / "img" / fname
            if not ip.exists():
                continue
            img = Image.open(ip)
            W, H = img.size
            rows = []
            for o in root.findall("object"):
                bb = o.find("bndbox")
                if bb is None:
                    continue
                x1, y1, x2, y2 = (float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
                r = xyxy_px_to_yolo("drone", x1, y1, x2, y2, W, H, min_px=1.5)
                if r:
                    rows.append(r)
            w.add(img, rows, f"dut_{split}_{xp.stem}", split)
    return w.finish({"note": "ground camera looking up at drones; official train/val/test splits"})


# ---------------------------------------------------------------- TTPLA
TTPLA_ID = "1Yz59yXCiPKS0_X4K3x9mW22NLnxjvrr0"
TTPLA_SPLIT = "https://raw.githubusercontent.com/R3ab/ttpla_dataset/master/splitting_dataset_txt/{}.txt"


def ttpla() -> dict:
    src = _unzip(_gdrive(TTPLA_ID, CACHE / "ttpla.zip"), CACHE / "ttpla")
    test = set()
    try:
        txt = urllib.request.urlopen(TTPLA_SPLIT.format("test"), timeout=60).read().decode()
        test = {Path(l.strip()).stem for l in txt.splitlines() if l.strip()}
    except Exception as e:  # pragma: no cover
        print(f"  (no official test list: {e}; using a hash split)")
    w = Writer(_fresh("ttpla"), "TTPLA (power lines + towers)", ["power_line"],
               "Research use (see github.com/R3ab/ttpla_dataset)",
               "https://github.com/R3ab/ttpla_dataset")
    cmap = {"cable": "power_line", "tower_lattice": "power_line",
            "tower_tucohy": "power_line", "tower_wooden": "power_line"}
    for jp in sorted(src.rglob("*.json")):
        d = json.loads(jp.read_text())
        ip = jp.with_suffix(".jpg")
        if "shapes" not in d or not ip.exists():
            continue
        img = Image.open(ip)
        W, H = img.size
        rows = []
        for sh in d["shapes"]:
            cls = cmap.get(str(sh.get("label", "")).lower())
            pts = np.asarray(sh.get("points", []), float)
            if cls and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
                r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H, min_px=2)
                if r:
                    rows.append(r)
        if jp.stem in test or (not test and _bucket(jp.stem) < .18):
            split = "test"
        else:
            split = "val" if _bucket(jp.stem) < .12 else "train"
        w.add(img, rows, f"ttpla_{jp.stem}", split)
    return w.finish({"note": "cables and pylons both mapped to power_line; official test list"})


# ---------------------------------------------------------------- Amazon AOT
AOT_S3 = "https://airborne-obj-detection-challenge-training.s3.amazonaws.com/part1/"


def aot(max_frames: int = 3600, crop: int = 1024, seed: int = 0) -> dict:
    """Bird/drone frames from Amazon's Airborne Object Tracking data (CDLA-Permissive).

    Frames are 2448x2048 grayscale and the targets are tiny, so instead of
    shrinking the frame we keep a full-resolution 1024x1024 crop around the
    targets (random offset) — the same trick tiled inference uses."""
    import pandas as pd
    gt = _http(AOT_S3 + "ImageSets/groundtruth.csv", CACHE / "aot" / "groundtruth.csv")
    df = pd.read_csv(gt, usecols=["flight_id", "img_name", "id", "gt_left", "gt_top", "gt_right", "gt_bottom"],
                     dtype={"flight_id": "category", "id": "category"})
    df = df.dropna(subset=["id", "gt_left"])
    df["kind"] = df["id"].astype(str).str.rstrip("0123456789").str.lower()
    df["cls"] = df["kind"].map({"bird": "bird", "flock": "bird", "drone": "drone"})
    tgt = df.dropna(subset=["cls"])
    rng = np.random.default_rng(seed)
    frames = tgt.drop_duplicates("img_name")[["flight_id", "img_name"]]
    drone_imgs = set(tgt[tgt.cls == "drone"].img_name)
    is_drone = frames.img_name.isin(drone_imgs)
    keep_d = frames[is_drone].iloc[::2]                       # every 2nd drone frame
    rest = frames[~is_drone]
    # spread bird frames over many flights: cap per flight, then sample
    rest = rest.assign(_k=rest.groupby("flight_id").cumcount(),
                       _n=rest.groupby("flight_id")["img_name"].transform("size"))
    rest = rest[rest._k % (rest._n // 12).clip(lower=1) == 0][["flight_id", "img_name"]]
    n_b = max(0, max_frames - len(keep_d))
    keep_b = rest.sample(min(n_b, len(rest)), random_state=seed)
    pick = pd.concat([keep_d, keep_b])
    boxes = defaultdict(list)
    for r in tgt[tgt.img_name.isin(set(pick.img_name))].itertuples():
        boxes[r.img_name].append((r.cls, r.gt_left, r.gt_top, r.gt_right, r.gt_bottom))
    print(f"  AOT: {len(pick)} frames ({len(keep_d)} with drones) from {pick.flight_id.nunique()} flights")

    w = Writer(_fresh("aot"), "Amazon Airborne Object Tracking (subset)", ["bird", "drone"],
               "CDLA-Permissive-1.0", "https://registry.opendata.aws/airborne-object-tracking/",
               max_side=crop)

    def fetch(row):
        url = f"{AOT_S3}Images/{row.flight_id}/{row.img_name}"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return row, r.read()
        except Exception:
            return row, None

    def split_of(fid):
        b = _bucket(fid)
        return "test" if b < .12 else ("val" if b < .22 else "train")

    rows_list = list(pick.itertuples())
    del df, tgt, frames, rest
    k = 0
    with ThreadPoolExecutor(12) as ex:
        for c0 in range(0, len(rows_list), 48):
            for row, data in ex.map(fetch, rows_list[c0:c0 + 48]):
                k += 1
                if data is None:
                    continue
                img = Image.open(io.BytesIO(data))
                W, H = img.size
                bb = np.array([b[1:] for b in boxes[row.img_name]], float)
                cx, cy = bb[:, [0, 2]].mean(), bb[:, [1, 3]].mean()
                x0 = int(np.clip(cx - crop / 2 + rng.integers(-crop // 3, crop // 3 + 1), 0, W - crop))
                y0 = int(np.clip(cy - crop / 2 + rng.integers(-crop // 3, crop // 3 + 1), 0, H - crop))
                out = []
                for cls, l, t, r_, b_ in boxes[row.img_name]:
                    l, r_ = max(l, x0), min(r_, x0 + crop)
                    t, b_ = max(t, y0), min(b_, y0 + crop)
                    if r_ - l > 1 and b_ - t > 1:
                        yr = xyxy_px_to_yolo(cls, l - x0, t - y0, r_ - x0, b_ - y0, crop, crop, min_px=1.0)
                        if yr:
                            out.append(yr)
                w.add(img.crop((x0, y0, x0 + crop, y0 + crop)), out,
                      f"aot_{row.flight_id[:8]}_{Path(row.img_name).stem[:19]}", split_of(row.flight_id))
                del data, img
            if c0 % 480 == 0:
                print(f"    {k}/{len(rows_list)}", flush=True)
    return w.finish({"note": f"full-resolution {crop}px crops around targets; split by flight"})


# ---------------------------------------------------------------- VisDrone-MOT (video)
VMOT_REPO = "Voxel51/visdrone-mot"
VMOT_MAP = {"pedestrian": "person", "people": "person", "bicycle": "vehicle", "car": "vehicle",
            "van": "vehicle", "truck": "vehicle", "tricycle": "vehicle", "awning-tricycle": "vehicle",
            "bus": "vehicle", "motor": "vehicle"}


def visdrone_mot() -> dict:
    """Drone video sequences (VisDrone2019-MOT val) with track IDs.
    Used only for TESTING detection on video and for tracking scores
    (writes mot_gt/<sequence>.txt in MOTChallenge format)."""
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(VMOT_REPO, repo_type="dataset", local_dir=str(CACHE / "visdrone_mot"),
                                 allow_patterns=["samples.json", "data/*"]))
    samples = json.loads((src / "samples.json").read_text())["samples"]
    out = _fresh("visdrone_mot")
    w = Writer(out, "VisDrone2019-MOT val (video)", ["person", "vehicle"],
               "CC BY-NC-SA 3.0", "https://github.com/VisDrone/VisDrone-Dataset")
    mot = defaultdict(list)
    seqs = []
    for s in sorted(samples, key=lambda s: (s["scene_id"], s["frame_number"])):
        img = Image.open(src / s["filepath"])
        W, H = img.size
        sc = min(1.0, w.max_side / max(W, H))
        rows = []
        for d in s.get("detections") or []:
            cls = VMOT_MAP.get(d["label"])
            if cls is None:
                continue
            x, y, bw, bh = d["bounding_box"]
            rows.append((CID[cls], x + bw / 2, y + bh / 2, bw, bh))
            mot[s["scene_id"]].append((s["frame_number"], d.get("index", -1), x * W * sc, y * H * sc,
                                       bw * W * sc, bh * H * sc, CID[cls]))
        stem = f"{s['scene_id']}_{s['frame_number']:07d}"
        w.add(img, rows, stem, "test")
        if s["scene_id"] not in seqs:
            seqs.append(s["scene_id"])
    (out / "mot_gt").mkdir(exist_ok=True)
    for sid, rows in mot.items():
        with open(out / "mot_gt" / f"{sid}.txt", "w") as f:
            for fr, tid, x, y, bw, bh, c in rows:
                f.write(f"{fr},{tid},{x:.1f},{y:.1f},{bw:.1f},{bh:.1f},1,{c},1\n")
    return w.finish({"sequences": seqs, "note": "video frames in order; MOT ground truth in mot_gt/"})


# ---------------------------------------------------------------- VisDrone-DET val as a clean test set
def visdrone_test() -> dict:
    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"
    src = _unzip(_http(url, CACHE / "VisDrone2019-DET-val.zip"), CACHE)
    w = Writer(_fresh("visdrone_test"), "VisDrone2019-DET val (human labels only)", ["person", "vehicle"],
               "Research use only (non-commercial)", "https://github.com/VisDrone/VisDrone-Dataset")
    C.visdrone_det(src / "VisDrone2019-DET-val", w, split="test")
    return w.finish({"note": "the 548 official val photos, never teacher-completed"})


def visdrone_devval() -> dict:
    """VisDrone-DET test-dev (1,610 photos, human labels) used as the VALIDATION set
    while training v2, so the 548 official val photos stay a clean test set."""
    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip"
    src = _unzip(_http(url, CACHE / "VisDrone2019-DET-test-dev.zip"), CACHE)
    w = Writer(_fresh("visdrone_devval"), "VisDrone2019-DET test-dev (used as val)", ["person", "vehicle"],
               "Research use only (non-commercial)", "https://github.com/VisDrone/VisDrone-Dataset")
    C.visdrone_det(src / "VisDrone2019-DET-test-dev", w, split="val")
    return w.finish({"note": "model-selection set for v2 training; human labels only"})


SOURCES = {"dut_antiuav": dut_antiuav, "ttpla": ttpla, "aot": aot,
           "visdrone_mot": visdrone_mot, "visdrone_test": visdrone_test, "visdrone_devval": visdrone_devval}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", choices=["all", *SOURCES])
    a = p.parse_args()
    for n in (SOURCES if a.name == "all" else [a.name]):
        print(f"[fetch] {n}")
        m = SOURCES[n]()
        print(f"[fetch] {n}: images {m['images']}  instances {m['instances']}")


if __name__ == "__main__":
    main()
