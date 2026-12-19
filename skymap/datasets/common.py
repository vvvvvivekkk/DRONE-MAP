"""
Shared helpers for real-dataset converters.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np
from PIL import Image

from ..classes import CLASS_ID, CLASSES

try:
    import cv2
except ImportError:            # pragma: no cover
    cv2 = None

YoloRow = tuple[int, float, float, float, float]


# --------------------------------------------------------------------------
@dataclass
class Writer:
    """Writes a YOLO dataset (images/<split>, labels/<split>) + source.json."""
    out: Path
    name: str
    covered: list[str]
    license: str
    homepage: str
    max_side: int = 1280
    jpeg_quality: int = 90
    counts: dict = field(default_factory=dict)
    n_images: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.out = Path(self.out)
        for s in ("train", "val"):
            (self.out / "images" / s).mkdir(parents=True, exist_ok=True)
            (self.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    def add(self, img: Image.Image | np.ndarray, rows: list[YoloRow], stem: str, split: str = "train") -> None:
        """rows are normalised YOLO rows relative to `img` (resize keeps them valid)."""
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        (self.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (self.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        w, h = img.size
        s = self.max_side / max(w, h)
        if s < 1.0:
            img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        img.save(self.out / "images" / split / f"{stem}.jpg", quality=self.jpeg_quality)
        with open(self.out / "labels" / split / f"{stem}.txt", "w") as f:
            for c, xc, yc, bw, bh in rows:
                f.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                self.counts[CLASSES[c]] = self.counts.get(CLASSES[c], 0) + 1
        self.n_images[split] = self.n_images.get(split, 0) + 1

    def finish(self, extra: Optional[dict] = None) -> dict:
        manifest = {
            "name": self.name,
            "covered": self.covered,
            "uncovered": [c for c in CLASSES if c not in self.covered],
            "license": self.license,
            "homepage": self.homepage,
            "images": self.n_images,
            "instances": self.counts,
            **(extra or {}),
        }
        (self.out / "source.json").write_text(json.dumps(manifest, indent=2))
        (self.out / "dataset.yaml").write_text(
            f"# {self.name} (real) — covered classes: {', '.join(self.covered)}\n"
            f"path: {self.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
            + ("test: images/test\n" if (self.out / "images" / "test").exists() else "")
            +
            "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
        return manifest


# --------------------------------------------------------------------------
def xywh_px_to_yolo(cls: str, x: float, y: float, w: float, h: float, W: int, H: int,
                    min_px: float = 2.0) -> Optional[YoloRow]:
    """Top-left pixel box -> clipped, normalised YOLO row."""
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(W), x + w), min(float(H), y + h)
    if x2 - x1 < min_px or y2 - y1 < min_px:
        return None
    return (CLASS_ID[cls], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def xyxy_px_to_yolo(cls: str, x1, y1, x2, y2, W, H, min_px: float = 2.0) -> Optional[YoloRow]:
    return xywh_px_to_yolo(cls, x1, y1, x2 - x1, y2 - y1, W, H, min_px)


def split_for(key: str, val_frac: float) -> str:
    """Deterministic split by a stable key (sequence / video name), so frames of
    the same clip never land in both train and val."""
    h = 0
    for ch in key:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return "val" if (h % 1000) / 1000.0 < val_frac else "train"


# --------------------------------------------------------------------------
# Segmentation masks -> boxes
# --------------------------------------------------------------------------
def mask_to_boxes(mask: np.ndarray, min_area_px: int = 30, max_boxes: int = 200,
                  close_px: int = 0) -> list[tuple[int, int, int, int]]:
    """Connected components of a binary mask -> list of (x1, y1, x2, y2)."""
    if cv2 is None:
        raise RuntimeError("opencv-python is required for mask conversion")
    m = mask.astype(np.uint8)
    if close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area_px:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return out[:max_boxes]


def safe_zones_from_free_mask(free: np.ndarray, min_radius_px: float, max_zones: int = 6,
                              cap_radius_px: Optional[float] = None) -> list[tuple[int, int, int, int]]:
    """
    Same rule as the synthetic generator: one zone per connected free region,
    centred on its clearance peak (distance-transform maximum), square inscribed
    in the clearance circle. Returns (x1, y1, x2, y2) boxes.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required")
    m = free.astype(np.uint8)
    # Treat the image border as an obstacle (we can't see what is beyond it).
    m[0, :] = m[-1, :] = 0
    m[:, 0] = m[:, -1] = 0
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, labels = cv2.connectedComponents(m, connectivity=8)
    zones = []
    for i in range(1, n):
        region = labels == i
        d = np.where(region, dist, 0)
        r = float(d.max())
        if r < min_radius_px:
            continue
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        r = min(r, cap_radius_px) if cap_radius_px else r
        a = r / math.sqrt(2)
        zones.append((r, (int(x - a), int(y - a), int(x + a), int(y + a))))
    zones.sort(key=lambda t: -t[0])
    return [b for _, b in zones[:max_zones]]


# --------------------------------------------------------------------------
# Video -> frames
# --------------------------------------------------------------------------
def iter_video_frames(path: Path, every_n: int = 15, dedup_thresh: float = 6.0,
                      max_frames: Optional[int] = None) -> Iterator[tuple[int, np.ndarray]]:
    """
    Yield (frame_index, RGB frame) every N frames, skipping near-duplicates
    (mean absolute difference on a 64x64 grayscale thumbnail below threshold).
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required for video")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    last = None
    idx = kept = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % every_n == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
            if last is None or float(np.abs(thumb - last).mean()) >= dedup_thresh:
                last = thumb
                yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                kept += 1
                if max_frames and kept >= max_frames:
                    break
        idx += 1
    cap.release()


def find_files(root: Path, patterns: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        out.extend(sorted(root.rglob(p)))
    return out
