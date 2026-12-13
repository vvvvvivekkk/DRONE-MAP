"""
Converters: public drone-view datasets -> SkyMap 9-class YOLO format.

Each function takes (src, writer, **opts) and fills the Writer.
Class mappings are explicit at the top of each converter so they are easy
to audit. Anything not mapped is dropped (never guessed).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .common import (Writer, find_files, iter_video_frames, mask_to_boxes, safe_zones_from_free_mask,
                     split_for, xywh_px_to_yolo, xyxy_px_to_yolo)

try:
    import cv2
except ImportError:            # pragma: no cover
    cv2 = None


# ==========================================================================
# VisDrone2019-DET  (images)   — person, vehicle
# ==========================================================================
VISDRONE_MAP = {1: "person", 2: "person",                       # pedestrian, people
                3: "vehicle", 4: "vehicle", 5: "vehicle",        # bicycle, car, van
                6: "vehicle", 7: "vehicle", 8: "vehicle",        # truck, tricycle, awning-tricycle
                9: "vehicle", 10: "vehicle"}                     # bus, motor
# 0 = "ignored region" (crowds nobody annotated), 11 = others -> dropped.


def visdrone_det(src: Path, w: Writer, val_frac: float = 0.0, split: Optional[str] = None, **_) -> None:
    """
    src: a VisDrone2019-DET-{train,val} folder with images/ and annotations/.
    Ignored regions are painted grey so unlabeled crowds don't become
    'background' the model is punished for detecting.
    """
    img_dir, ann_dir = src / "images", src / "annotations"
    split = split or ("val" if "val" in src.name.lower() else "train")
    for img_path in sorted(img_dir.glob("*.jpg")):
        ann = ann_dir / f"{img_path.stem}.txt"
        if not ann.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        draw = ImageDraw.Draw(img)
        rows = []
        for line in ann.read_text().splitlines():
            p = [s for s in line.strip().split(",") if s != ""]
            if len(p) < 6:
                continue
            x, y, bw, bh, score, cat = (int(v) for v in p[:6])
            if cat == 0 or score == 0:
                draw.rectangle([x, y, x + bw, y + bh], fill=(114, 114, 114))
                continue
            cls = VISDRONE_MAP.get(cat)
            if cls is None:
                continue
            r = xywh_px_to_yolo(cls, x, y, bw, bh, W, H)
            if r:
                rows.append(r)
        w.add(img, rows, f"visdrone_{img_path.stem}", split)


# ==========================================================================
# VisDrone2019-VID  (video sequences)   — person, vehicle
# ==========================================================================
def visdrone_vid(src: Path, w: Writer, every_n: int = 10, val_frac: float = 0.15, **_) -> None:
    """
    src: VisDrone2019-VID-{train,val} with sequences/<seq>/0000001.jpg and
    annotations/<seq>.txt (frame,target_id,x,y,w,h,score,category,trunc,occ).
    Keeps every Nth frame; whole sequences go to one split.
    """
    seq_root, ann_root = src / "sequences", src / "annotations"
    for seq in sorted(p for p in seq_root.iterdir() if p.is_dir()):
        ann = ann_root / f"{seq.name}.txt"
        if not ann.exists():
            continue
        per_frame: dict[int, list] = defaultdict(list)
        for line in ann.read_text().splitlines():
            p = [s for s in line.strip().split(",") if s != ""]
            if len(p) < 8:
                continue
            fr, _tid, x, y, bw, bh, score, cat = (int(v) for v in p[:8])
            per_frame[fr].append((x, y, bw, bh, score, cat))
        split = split_for(seq.name, val_frac)
        frames = sorted(seq.glob("*.jpg"))
        for fp in frames[::every_n]:
            fr = int(fp.stem)
            img = Image.open(fp).convert("RGB")
            W, H = img.size
            draw = ImageDraw.Draw(img)
            rows = []
            for x, y, bw, bh, score, cat in per_frame.get(fr, []):
                if cat == 0 or score == 0:
                    draw.rectangle([x, y, x + bw, y + bh], fill=(114, 114, 114))
                    continue
                cls = VISDRONE_MAP.get(cat)
                r = xywh_px_to_yolo(cls, x, y, bw, bh, W, H) if cls else None
                if r:
                    rows.append(r)
            w.add(img, rows, f"visdronevid_{seq.name}_{fr:07d}", split)


# ==========================================================================
# Stanford Drone Dataset  (top-down campus video)   — person, vehicle
# ==========================================================================
SDD_MAP = {"Pedestrian": "person", "Skater": "person", "Biker": "person",
           "Cart": "vehicle", "Car": "vehicle", "Bus": "vehicle"}


def stanford_drone(src: Path, w: Writer, every_n: int = 30, val_frac: float = 0.15,
                   max_frames_per_video: int = 400, **_) -> None:
    """
    src: SDD root with videos/<scene>/videoN/video.mov and
    annotations/<scene>/videoN/annotations.txt
    (track_id xmin ymin xmax ymax frame lost occluded generated "label").
    """
    for ann in sorted((src / "annotations").rglob("annotations.txt")):
        rel = ann.parent.relative_to(src / "annotations")
        video = src / "videos" / rel / "video.mov"
        if not video.exists():
            continue
        per_frame: dict[int, list] = defaultdict(list)
        for line in ann.read_text().splitlines():
            p = line.strip().split()
            if len(p) < 10:
                continue
            x1, y1, x2, y2, fr, lost = (int(v) for v in p[1:7])
            label = p[9].strip('"')
            if lost == 1 or label not in SDD_MAP:
                continue
            per_frame[fr].append((SDD_MAP[label], x1, y1, x2, y2))
        key = str(rel).replace("/", "_").replace("\\", "_")
        split = split_for(key, val_frac)
        for fr, frame in iter_video_frames(video, every_n=every_n, max_frames=max_frames_per_video):
            H, W = frame.shape[:2]
            rows = [r for r in (xyxy_px_to_yolo(c, a, b, cc, d, W, H) for c, a, b, cc, d in per_frame.get(fr, [])) if r]
            w.add(frame, rows, f"sdd_{key}_{fr:07d}", split)


# ==========================================================================
# Semantic Drone Dataset (TU Graz)  — person, vehicle, tree, building, safe_landing
# ==========================================================================
# class ids in label_images_semantic/*.png
SDD_TUG = {"paved-area": 1, "dirt": 2, "grass": 3, "gravel": 4, "water": 5, "rocks": 6, "pool": 7,
           "vegetation": 8, "roof": 9, "wall": 10, "window": 11, "door": 12, "fence": 13, "fence-pole": 14,
           "person": 15, "dog": 16, "car": 17, "bicycle": 18, "tree": 19, "bald-tree": 20,
           "ar-marker": 21, "obstacle": 22, "conflicting": 23}


def semantic_drone(src: Path, w: Writer, val_frac: float = 0.15, work_side: int = 1500,
                   min_zone_frac: float = 0.035, **_) -> None:
    """
    src: folder containing original_images/*.jpg and label_images_semantic/*.png
    (Kaggle mirror: 'semantic-drone-dataset'). 400 nadir images, 5-30 m altitude.

    Safe landing zones are DERIVED from the masks with the same rule as the
    synthetic data: flat, obstacle-free surfaces (paved, dirt, grass, gravel,
    flat roof) -> clearance peak per region.
    """
    imgs = find_files(src, ["original_images/*.jpg"])
    for ip in imgs:
        mp = next(iter(find_files(src, [f"label_images_semantic/{ip.stem}.png"])), None)
        if mp is None:
            continue
        img = Image.open(ip).convert("RGB")
        mask = np.array(Image.open(mp))
        if mask.ndim == 3:
            mask = mask[..., 0]
        # Work at reduced resolution (masks are 6000x4000).
        s = work_side / max(img.size)
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
            mask = np.array(Image.fromarray(mask).resize(img.size, Image.NEAREST))
        H, W = mask.shape
        rows = []

        def add(cls, ids, min_area, close=0):
            for x1, y1, x2, y2 in mask_to_boxes(np.isin(mask, ids), min_area, close_px=close):
                r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H)
                if r:
                    rows.append(r)

        add("person", [SDD_TUG["person"]], 25)
        add("vehicle", [SDD_TUG["car"], SDD_TUG["bicycle"]], 60)
        add("tree", [SDD_TUG["tree"], SDD_TUG["bald-tree"]], 400, close=5)
        add("building", [SDD_TUG["roof"]], 2500, close=7)
        free = np.isin(mask, [SDD_TUG["paved-area"], SDD_TUG["dirt"], SDD_TUG["grass"], SDD_TUG["gravel"]])
        for x1, y1, x2, y2 in safe_zones_from_free_mask(free, min_zone_frac * max(W, H)):
            r = xyxy_px_to_yolo("safe_landing", x1, y1, x2, y2, W, H)
            if r:
                rows.append(r)
        w.add(img, rows, f"tugraz_{ip.stem}", split_for(ip.stem, val_frac))


# ==========================================================================
# UAVid  (oblique 4K city video frames)  — building, tree, vehicle, person
# ==========================================================================
UAVID_RGB = {"building": (128, 0, 0), "road": (128, 64, 128), "tree": (0, 128, 0),
             "low_vegetation": (128, 128, 0), "moving_car": (64, 0, 128),
             "static_car": (192, 0, 192), "human": (64, 64, 0), "clutter": (0, 0, 0)}


def uavid(src: Path, w: Writer, val_frac: float = 0.0, work_side: int = 1600, **_) -> None:
    """
    src: uavid_train / uavid_val with seqN/Images/*.png and seqN/Labels/*.png
    (RGB colour-coded masks).
    """
    for img_path in sorted(src.rglob("Images/*.png")):
        lbl = img_path.parent.parent / "Labels" / img_path.name
        if not lbl.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        lab = Image.open(lbl).convert("RGB")
        s = work_side / max(img.size)
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
            lab = lab.resize(img.size, Image.NEAREST)
        m = np.array(lab)
        H, W = m.shape[:2]

        def is_(name):
            return np.all(m == np.array(UAVID_RGB[name], dtype=m.dtype), axis=2)

        rows = []
        for cls, mask, area, close in (("person", is_("human"), 20, 0),
                                       ("vehicle", is_("moving_car") | is_("static_car"), 60, 3),
                                       ("tree", is_("tree"), 500, 5),
                                       ("building", is_("building"), 3000, 7)):
            for x1, y1, x2, y2 in mask_to_boxes(mask, area, close_px=close):
                r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H)
                if r:
                    rows.append(r)
        seq = img_path.parent.parent.name
        split = "val" if "val" in str(src).lower() else split_for(seq, val_frac)
        w.add(img, rows, f"uavid_{seq}_{img_path.stem}", split)


# ==========================================================================
# Aeroscapes  — person, vehicle, drone, building
# ==========================================================================
AERO = {"person": 1, "bike": 2, "car": 3, "drone": 4, "boat": 5, "animal": 6, "obstacle": 7,
        "construction": 8, "vegetation": 9, "road": 10, "sky": 11}


def aeroscapes(src: Path, w: Writer, val_frac: float = 0.15, **_) -> None:
    """src: aeroscapes root with JPEGImages/*.jpg and SegmentationClass/*.png (class index)."""
    for ip in sorted((src / "JPEGImages").glob("*.jpg")):
        mp = src / "SegmentationClass" / f"{ip.stem}.png"
        if not mp.exists():
            continue
        img = Image.open(ip).convert("RGB")
        m = np.array(Image.open(mp))
        if m.ndim == 3:
            m = m[..., 0]
        H, W = m.shape
        rows = []
        for cls, ids, area, close in (("person", [AERO["person"]], 20, 0),
                                      ("vehicle", [AERO["bike"], AERO["car"]], 40, 0),
                                      ("drone", [AERO["drone"]], 15, 0),
                                      ("building", [AERO["construction"]], 1500, 7)):
            for x1, y1, x2, y2 in mask_to_boxes(np.isin(m, ids), area, close_px=close):
                r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H)
                if r:
                    rows.append(r)
        # Sequence id is the filename prefix before the last underscore.
        seq = ip.stem.rsplit("_", 1)[0]
        w.add(img, rows, f"aero_{ip.stem}", split_for(seq, val_frac))


# ==========================================================================
# Amazon Airborne Object Tracking (AOT)  — bird, drone   (air-to-air)
# ==========================================================================
def aot(src: Path, w: Writer, every_n: int = 10, val_frac: float = 0.15,
        include_aircraft_as_drone: bool = False, **_) -> None:
    """
    src: a downloaded AOT part folder with ImageSets/groundtruth.json and
    Images/<flight_id>/*.png. Entity ids look like "Bird1", "Drone2",
    "Airplane1", "Helicopter1", "Flock3".
    Only frames with at least one bird/drone are kept (plus every 5th empty
    frame as negatives).
    """
    gt_path = next(iter(find_files(src, ["groundtruth.json"])), None)
    if gt_path is None:
        raise FileNotFoundError(f"groundtruth.json not found under {src}")
    gt = json.loads(gt_path.read_text())
    samples = gt.get("samples", gt)
    for flight_id, sample in samples.items():
        img_dir = next(iter(find_files(src, [f"Images/{flight_id}"])), None)
        if img_dir is None or not img_dir.is_dir():
            continue
        per_img: dict[str, list] = defaultdict(list)
        for e in sample.get("entities", []):
            name = e.get("img_name")
            eid = str(e.get("id", ""))
            bb = e.get("bb")
            if not name or not bb:
                continue
            kind = eid.rstrip("0123456789").lower()
            cls = {"bird": "bird", "flock": "bird", "drone": "drone"}.get(kind)
            if cls is None and include_aircraft_as_drone and kind in ("airplane", "helicopter"):
                cls = "drone"
            if cls:
                per_img[name].append((cls, *bb))
        split = split_for(flight_id, val_frac)
        files = sorted(img_dir.glob("*.png"))
        for k, fp in enumerate(files[::every_n]):
            boxes = per_img.get(fp.name, [])
            if not boxes and k % 5:
                continue
            img = Image.open(fp).convert("RGB")
            W, H = img.size
            rows = [r for r in (xywh_px_to_yolo(c, x, y, bw, bh, W, H, min_px=1.5) for c, x, y, bw, bh in boxes) if r]
            w.add(img, rows, f"aot_{flight_id}_{fp.stem}", split)


# ==========================================================================
# Generic: Pascal VOC XML  (Det-Fly: drone-to-drone)
# ==========================================================================
def voc(src: Path, w: Writer, class_map: Optional[dict] = None, val_frac: float = 0.15, prefix: str = "voc", **_) -> None:
    class_map = class_map or {"drone": "drone", "uav": "drone", "bird": "bird"}
    for xp in sorted(src.rglob("*.xml")):
        root = ET.parse(xp).getroot()
        fname = root.findtext("filename") or (xp.stem + ".jpg")
        cand = list(xp.parent.parent.rglob(fname)) or list(src.rglob(fname))
        if not cand:
            continue
        img = Image.open(cand[0]).convert("RGB")
        W, H = img.size
        rows = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            cls = class_map.get(name)
            bb = obj.find("bndbox")
            if cls is None or bb is None:
                continue
            x1, y1, x2, y2 = (float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
            r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H, min_px=1.5)
            if r:
                rows.append(r)
        w.add(img, rows, f"{prefix}_{xp.stem}", split_for(xp.stem[:6], val_frac))


# ==========================================================================
# Generic: LabelMe JSON  (TTPLA: power lines & towers)
# ==========================================================================
def labelme(src: Path, w: Writer, class_map: Optional[dict] = None, val_frac: float = 0.15,
            prefix: str = "labelme", **_) -> None:
    class_map = class_map or {"cable": "power_line", "tower_lattice": "power_line",
                              "tower_tucohy": "power_line", "tower_wooden": "power_line"}
    for jp in sorted(src.rglob("*.json")):
        try:
            d = json.loads(jp.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if "shapes" not in d:
            continue
        ip = jp.with_name(d.get("imagePath", jp.stem + ".jpg")).resolve()
        if not ip.exists():
            alts = list(jp.parent.glob(jp.stem + ".*"))
            alts = [a for a in alts if a.suffix.lower() in (".jpg", ".jpeg", ".png")]
            if not alts:
                continue
            ip = alts[0]
        img = Image.open(ip).convert("RGB")
        W, H = img.size
        rows = []
        for sh in d["shapes"]:
            cls = class_map.get(str(sh.get("label", "")).lower())
            pts = np.asarray(sh.get("points", []), float)
            if cls is None or len(pts) < 2:
                continue
            x1, y1 = pts.min(0)
            x2, y2 = pts.max(0)
            r = xyxy_px_to_yolo(cls, x1, y1, x2, y2, W, H, min_px=2)
            if r:
                rows.append(r)
        w.add(img, rows, f"{prefix}_{jp.stem}", split_for(jp.stem, val_frac))


# ==========================================================================
# Unlabeled video (your own footage) -> frames only (for auto-labeling)
# ==========================================================================
def video_frames_only(src: Path, w: Writer, every_n: int = 15, val_frac: float = 0.0,
                      max_frames_per_video: int = 2000, **_) -> None:
    vids = [p for p in sorted(src.rglob("*")) if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".m4v")]
    for v in vids:
        split = split_for(v.stem, val_frac)
        for fr, frame in iter_video_frames(v, every_n=every_n, max_frames=max_frames_per_video):
            w.add(frame, [], f"own_{v.stem}_{fr:07d}", split)
