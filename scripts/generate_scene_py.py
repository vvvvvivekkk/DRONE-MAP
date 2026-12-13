"""
Pure-Python fallback scene generator — no Blender required.

Renders simplified top-down drone-view scenes using PIL + numpy only. Same
output format as the Blender script (images/ + labels/ with YOLO bboxes +
classes 0=safe_landing, 1=obstacle). Lower fidelity, but runs anywhere.

Purpose:
  - CI / unit tests can produce real data
  - Quick-start demo without installing Blender
  - A sanity-check baseline — if a model can't learn from these clean 2D
    scenes, something's wrong with the training code before we blame
    sim-to-real.

Usage:
    python scripts/generate_scene_py.py --count 50 --out data/sample_py
    python scripts/generate_scene_py.py --count 100 --out data/dev \\
        --config config/scene_packs/hyderabad.yaml --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import numpy as np
    import yaml
    from PIL import Image, ImageDraw
except ImportError as e:
    print(f"Missing dep: {e}. `pip install pyyaml pillow numpy`.", file=sys.stderr)
    sys.exit(1)


# -------------------------------------------------------------------
# Geometry helpers — everything is 2D top-down in world meters
# -------------------------------------------------------------------
@dataclass
class Rect:
    x: float   # center x in meters
    y: float   # center y in meters
    w: float
    h: float

    @property
    def x1(self) -> float: return self.x - self.w / 2
    @property
    def x2(self) -> float: return self.x + self.w / 2
    @property
    def y1(self) -> float: return self.y - self.h / 2
    @property
    def y2(self) -> float: return self.y + self.h / 2

    def overlaps(self, other: "Rect", margin: float = 0.0) -> bool:
        return (
            self.x1 - margin < other.x2
            and self.x2 + margin > other.x1
            and self.y1 - margin < other.y2
            and self.y2 + margin > other.y1
        )


@dataclass
class Circle:
    x: float
    y: float
    r: float

    def box(self) -> Rect:
        return Rect(self.x, self.y, self.r * 2, self.r * 2)


@dataclass
class Building:
    rect: Rect
    height_m: float
    wall_rgb: tuple[int, int, int]
    rooftop_obstacles: list[Circle] = field(default_factory=list)


def _rgb01_to_u8(rgb: list[float] | tuple[float, ...]) -> tuple[int, int, int]:
    return (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))


# -------------------------------------------------------------------
# Place buildings without overlap
# -------------------------------------------------------------------
def place_buildings(cfg: dict, rng: random.Random) -> list[Building]:
    area_size = cfg["area"]["size_meters"]
    b_cfg = cfg["buildings"]
    n_target = rng.randint(b_cfg["count_min"], b_cfg["count_max"])
    gap = b_cfg["min_gap_m"]
    placed: list[Building] = []
    attempts = 0
    while len(placed) < n_target and attempts < 500:
        attempts += 1
        w = rng.uniform(b_cfg["footprint_m_min"], b_cfg["footprint_m_max"])
        h = rng.uniform(b_cfg["footprint_m_min"], b_cfg["footprint_m_max"])
        x = rng.uniform(-area_size / 2 + w / 2 + 1, area_size / 2 - w / 2 - 1)
        y = rng.uniform(-area_size / 2 + h / 2 + 1, area_size / 2 - h / 2 - 1)
        rect = Rect(x, y, w, h)
        if any(rect.overlaps(b.rect, margin=gap) for b in placed):
            continue
        placed.append(Building(
            rect=rect,
            height_m=rng.uniform(b_cfg["height_m_min"], b_cfg["height_m_max"]),
            wall_rgb=_rgb01_to_u8(rng.choice(b_cfg["wall_color_rgb_options"])),
        ))
    return placed


# -------------------------------------------------------------------
# Populate rooftops with obstacles
# -------------------------------------------------------------------
def populate_rooftops(buildings: list[Building], cfg: dict, rng: random.Random) -> None:
    ro = cfg.get("rooftop_obstacles", {})
    for b in buildings:
        half_w = b.rect.w / 2 - 0.3
        half_h = b.rect.h / 2 - 0.3

        # Water tank
        wt = ro.get("water_tank")
        if wt and rng.random() < wt["probability_per_roof"]:
            size_m = rng.uniform(wt["size_cm_min"] / 100, wt["size_cm_max"] / 100)
            ox = b.rect.x + rng.uniform(-half_w, half_w)
            oy = b.rect.y + rng.uniform(-half_h, half_h)
            b.rooftop_obstacles.append(Circle(ox, oy, size_m / 2))

        # AC units
        ac = ro.get("ac_unit")
        if ac:
            n = rng.randint(ac["count_per_roof_min"], ac["count_per_roof_max"])
            s = ac["size_cm"] / 100
            for _ in range(n):
                ox = b.rect.x + rng.uniform(-half_w, half_w)
                oy = b.rect.y + rng.uniform(-half_h, half_h)
                b.rooftop_obstacles.append(Circle(ox, oy, s / 2))

        # Satellite dish
        sat = ro.get("satellite_dish")
        if sat and rng.random() < sat["probability_per_roof"]:
            s = sat["size_cm"] / 100
            ox = b.rect.x + rng.uniform(-half_w, half_w)
            oy = b.rect.y + rng.uniform(-half_h, half_h)
            b.rooftop_obstacles.append(Circle(ox, oy, s / 2))

        # Laundry rack
        laundry = ro.get("laundry_rack")
        if laundry and rng.random() < laundry["probability_per_roof"]:
            s = laundry["size_cm"] / 100
            ox = b.rect.x + rng.uniform(-half_w, half_w)
            oy = b.rect.y + rng.uniform(-half_h, half_h)
            b.rooftop_obstacles.append(Circle(ox, oy, s / 2))


# -------------------------------------------------------------------
# Compute safe landing zones (clear circles on rooftops)
# -------------------------------------------------------------------
def find_safe_landing_zones(buildings: list[Building], cfg: dict) -> list[Circle]:
    """
    One safe zone per rooftop: the point with maximum clearance from roof edges
    and rooftop obstacles (a discrete distance-transform peak).

    Why one-per-roof instead of a tiled grid: grid tile boundaries are arbitrary
    and invisible in the image, so a detector cannot learn them. The clearance
    peak is fully determined by visible geometry (roof edges + obstacles), so it
    is a learnable target. Radius = clearance, capped so huge roofs don't produce
    giant boxes.
    """
    lz = cfg["landing_zone"]
    r_min = lz["min_clear_radius_m"]
    r_cap = lz.get("max_zone_radius_m", 4.0)
    inset = 0.3          # parapet margin
    grid = 0.25          # search resolution in metres
    zones: list[Circle] = []
    for b in buildings:
        half_w = b.rect.w / 2 - inset
        half_h = b.rect.h / 2 - inset
        if half_w < r_min or half_h < r_min:
            continue
        best_c, best_xy = -1.0, (b.rect.x, b.rect.y)
        nx = int(2 * half_w / grid) + 1
        ny = int(2 * half_h / grid) + 1
        for i in range(nx):
            lx = -half_w + i * grid
            for j in range(ny):
                ly = -half_h + j * grid
                c = min(half_w - abs(lx), half_h - abs(ly))   # distance to roof edge
                if c <= best_c:
                    continue
                wx, wy = b.rect.x + lx, b.rect.y + ly
                for ob in b.rooftop_obstacles:
                    d = math.hypot(wx - ob.x, wy - ob.y) - ob.r
                    if d < c:
                        c = d
                        if c <= best_c:
                            break
                if c > best_c:
                    best_c, best_xy = c, (wx, wy)
        if best_c >= r_min:
            zones.append(Circle(best_xy[0], best_xy[1], min(best_c, r_cap)))
    return zones


# -------------------------------------------------------------------
# Street clutter
# -------------------------------------------------------------------
def place_street_clutter(cfg: dict, buildings: list[Building], rng: random.Random):
    area_size = cfg["area"]["size_meters"]
    area_sqm = area_size * area_size
    so = cfg.get("street_obstacles", {})
    trees: list[Circle] = []
    vehicles: list[tuple[Rect, tuple[int, int, int]]] = []

    tree_cfg = so.get("tree")
    if tree_cfg:
        density = rng.uniform(tree_cfg["density_per_sqm_min"], tree_cfg["density_per_sqm_max"])
        for _ in range(int(density * area_sqm)):
            x = rng.uniform(-area_size / 2, area_size / 2)
            y = rng.uniform(-area_size / 2, area_size / 2)
            if any(b.rect.overlaps(Rect(x, y, 0.1, 0.1)) for b in buildings):
                continue
            trees.append(Circle(x, y, rng.uniform(1.0, 2.0)))

    v_cfg = so.get("vehicle")
    if v_cfg:
        density = rng.uniform(v_cfg["density_per_sqm_min"], v_cfg["density_per_sqm_max"])
        for _ in range(int(density * area_sqm)):
            x = rng.uniform(-area_size / 2, area_size / 2)
            y = rng.uniform(-area_size / 2, area_size / 2)
            if any(b.rect.overlaps(Rect(x, y, 2.0, 1.0), margin=1.0) for b in buildings):
                continue
            color = _rgb01_to_u8(rng.choice(v_cfg["color_rgb_options"]))
            vehicles.append((Rect(x, y, rng.uniform(1.8, 2.5), rng.uniform(0.8, 1.0)), color))
    return trees, vehicles


# -------------------------------------------------------------------
# Render — simple top-down orthographic projection to image
# -------------------------------------------------------------------
def render_scene(
    cfg: dict,
    buildings: list[Building],
    trees: list[Circle],
    vehicles: list[tuple[Rect, tuple[int, int, int]]],
    safe_zones: list[Circle],
    rng: random.Random,
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    """Returns (image, YOLO bboxes). Uses orthographic world->image projection."""
    W = cfg["camera"]["image_width"]
    H = cfg["camera"]["image_height"]
    area_size = cfg["area"]["size_meters"]

    # Field of view projected to ground (simple orthographic approximation)
    altitude = rng.uniform(cfg["camera"]["altitude_m_min"], cfg["camera"]["altitude_m_max"])
    fov_rad = math.radians(cfg["camera"]["fov_degrees"])
    visible_half = altitude * math.tan(fov_rad / 2)
    visible = min(visible_half, area_size / 2)
    px_per_m = (W / 2) / visible

    cx_world = rng.uniform(-area_size / 4, area_size / 4)
    cy_world = rng.uniform(-area_size / 4, area_size / 4)

    def w2p(x_m: float, y_m: float) -> tuple[int, int]:
        """World metres → image pixels (y flipped so north is up)."""
        px = int((x_m - cx_world) * px_per_m + W / 2)
        py = int(H / 2 - (y_m - cy_world) * px_per_m)
        return px, py

    # Lighting-tinted ground
    ground = _rgb01_to_u8(cfg["area"]["ground_rgb"])
    sun_elev = rng.uniform(
        cfg["lighting"]["sun_elevation_deg_min"],
        cfg["lighting"]["sun_elevation_deg_max"],
    )
    brightness = 0.6 + 0.4 * (sun_elev / 90.0)
    ground = tuple(int(c * brightness) for c in ground)
    img = Image.new("RGB", (W, H), ground)
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Street clutter (drawn under buildings)
    for tree in trees:
        p1 = w2p(tree.x - tree.r, tree.y - tree.r)
        p2 = w2p(tree.x + tree.r, tree.y + tree.r)
        draw.ellipse([p1[0], p2[1], p2[0], p1[1]], fill=(40, 90, 30), outline=(20, 55, 15))

    for v_rect, color in vehicles:
        p1 = w2p(v_rect.x1, v_rect.y1)
        p2 = w2p(v_rect.x2, v_rect.y2)
        draw.rectangle([min(p1[0], p2[0]), min(p1[1], p2[1]),
                       max(p1[0], p2[0]), max(p1[1], p2[1])], fill=color, outline=(0, 0, 0))

    # 2. Buildings (height → shadow offset)
    for b in buildings:
        # Shadow first
        s_dx_m = b.height_m * 0.08
        s_dy_m = b.height_m * 0.08
        s_p1 = w2p(b.rect.x1 + s_dx_m, b.rect.y1 - s_dy_m)
        s_p2 = w2p(b.rect.x2 + s_dx_m, b.rect.y2 - s_dy_m)
        draw.rectangle([min(s_p1[0], s_p2[0]), min(s_p1[1], s_p2[1]),
                       max(s_p1[0], s_p2[0]), max(s_p1[1], s_p2[1])], fill=(0, 0, 0, 100))
        # Walls (darker bottom edge)
        p1 = w2p(b.rect.x1, b.rect.y1)
        p2 = w2p(b.rect.x2, b.rect.y2)
        wall = tuple(int(c * 0.75) for c in b.wall_rgb)
        draw.rectangle([min(p1[0], p2[0]), min(p1[1], p2[1]),
                       max(p1[0], p2[0]), max(p1[1], p2[1])], fill=wall)
        # Rooftop (lit top)
        inset_px = max(2, int(b.height_m * 0.4))
        draw.rectangle([
            min(p1[0], p2[0]) + inset_px, min(p1[1], p2[1]) + inset_px,
            max(p1[0], p2[0]) - inset_px, max(p1[1], p2[1]) - inset_px,
        ], fill=b.wall_rgb)

    # 3. Rooftop obstacles
    obstacle_pixel_boxes: list[tuple[int, int, int, int]] = []
    for b in buildings:
        for ob in b.rooftop_obstacles:
            p1 = w2p(ob.x - ob.r, ob.y - ob.r)
            p2 = w2p(ob.x + ob.r, ob.y + ob.r)
            # Water-tank blue is a common choice; keep it simple
            draw.ellipse([min(p1[0], p2[0]), min(p1[1], p2[1]),
                          max(p1[0], p2[0]), max(p1[1], p2[1])],
                         fill=(30, 60, 140), outline=(0, 20, 60))
            obstacle_pixel_boxes.append((p1[0], p2[1], p2[0], p1[1]))
    for tree in trees:
        p1 = w2p(tree.x - tree.r, tree.y - tree.r)
        p2 = w2p(tree.x + tree.r, tree.y + tree.r)
        obstacle_pixel_boxes.append((min(p1[0], p2[0]), min(p1[1], p2[1]),
                                      max(p1[0], p2[0]), max(p1[1], p2[1])))
    for v_rect, _color in vehicles:
        p1 = w2p(v_rect.x1, v_rect.y1)
        p2 = w2p(v_rect.x2, v_rect.y2)
        obstacle_pixel_boxes.append((min(p1[0], p2[0]), min(p1[1], p2[1]),
                                      max(p1[0], p2[0]), max(p1[1], p2[1])))

    # 4. Safe landing zone markers (drawn faintly for human eyes; the training signal is the bbox)
    safe_pixel_boxes: list[tuple[int, int, int, int]] = []
    for sz in safe_zones:
        p1 = w2p(sz.x - sz.r, sz.y - sz.r)
        p2 = w2p(sz.x + sz.r, sz.y + sz.r)
        box = (min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1]))
        if box[2] <= 0 or box[0] >= W or box[3] <= 0 or box[1] >= H:
            continue
        safe_pixel_boxes.append(box)

    # 5. Lighting pass — apply haze as alpha overlay
    haze = rng.uniform(
        cfg["lighting"]["haze_density_min"],
        cfg["lighting"]["haze_density_max"],
    )
    if haze > 0.01:
        arr = np.array(img, dtype=np.float32)
        tint = np.array([200, 200, 210], dtype=np.float32)
        arr = arr * (1 - haze) + tint * haze
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # 6. Build YOLO labels from pixel boxes
    yolo_rows: list[tuple[int, float, float, float, float]] = []
    for cls_idx, boxes in ((0, safe_pixel_boxes), (1, obstacle_pixel_boxes)):
        for x1, y1, x2, y2 in boxes:
            x1c = max(0, min(W - 1, x1))
            x2c = max(0, min(W - 1, x2))
            y1c = max(0, min(H - 1, y1))
            y2c = max(0, min(H - 1, y2))
            if x2c - x1c < 3 or y2c - y1c < 3:
                continue
            xc = (x1c + x2c) / 2 / W
            yc = (y1c + y2c) / 2 / H
            w_n = (x2c - x1c) / W
            h_n = (y2c - y1c) / H
            yolo_rows.append((cls_idx, xc, yc, w_n, h_n))

    return img, yolo_rows


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Pure-Python fallback scene generator (no Blender).")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("data/sample_py"))
    p.add_argument("--config", type=Path, default=Path("config/scene_config.yaml"))
    p.add_argument("--seed", type=int, default=0, help="Random seed (0 = system entropy).")
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.0,
                   help="Fraction held out for validation (e.g. 0.15). When > 0, writes "
                        "images/{train,val} + labels/{train,val} and a ready-to-train dataset.yaml.")
    p.add_argument("--quiet", action="store_true", help="Print progress every 100 images only.")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    split = args.val_frac > 0
    subsets = ("train", "val") if split else ("",)
    for s in subsets:
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed or None)
    n_val = int(round(args.count * args.val_frac)) if split else 0

    print(f"[dronemap-py] Rendering {args.count} scenes using config `{args.config}` -> {args.out}"
          + (f" (train={args.count - n_val}, val={n_val})" if split else ""))
    for i, idx in enumerate(range(args.start_idx, args.start_idx + args.count)):
        buildings = place_buildings(cfg, rng)
        populate_rooftops(buildings, cfg, rng)
        safe_zones = find_safe_landing_zones(buildings, cfg)
        trees, vehicles = place_street_clutter(cfg, buildings, rng)
        img, rows = render_scene(cfg, buildings, trees, vehicles, safe_zones, rng)

        subset = ("val" if i < n_val else "train") if split else ""
        stem = f"urban_{idx:06d}"
        img.save(args.out / "images" / subset / f"{stem}.png")
        with open(args.out / "labels" / subset / f"{stem}.txt", "w") as f:
            for cls, xc, yc, w, h in rows:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

        if not args.quiet or (i + 1) % 100 == 0 or i + 1 == args.count:
            n_safe = sum(1 for r in rows if r[0] == 0)
            n_obs = sum(1 for r in rows if r[0] == 1)
            print(f"  {i + 1}/{args.count}: {stem}.png  "
                  f"buildings={len(buildings)} safe={n_safe} obstacle={n_obs}")

    if split:
        (args.out / "dataset.yaml").write_text(
            "# Auto-generated by scripts/generate_scene_py.py\n"
            f"path: {args.out.resolve().as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            "  0: safe_landing\n"
            "  1: obstacle\n"
        )
        print(f"[dronemap-py] Wrote {args.out / 'dataset.yaml'}")

    print(f"[dronemap-py] Done. {args.count} images + labels at {args.out}")


if __name__ == "__main__":
    main()
