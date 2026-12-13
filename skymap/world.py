"""
Procedural 3D city world.

Coordinate frame: x = east, y = north, z = up, metres. Ground is z = 0.
The world is the "map" (static layer) plus dynamic agents. The same world
object feeds the renderer (synthetic training data), the occupancy map
(route planning) and the mission simulator.

Every object is a list of renderable primitives tagged with a class name (or
None for unlabeled scenery such as roads and the ground).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
RGB = tuple[float, float, float]   # 0..1


@dataclass
class Box:
    """Cuboid. (cx, cy) centre of footprint, z0 base height, yaw in radians."""
    cx: float
    cy: float
    z0: float
    w: float      # along local x
    d: float      # along local y
    h: float
    color: RGB
    yaw: float = 0.0


@dataclass
class Prism:
    """n-sided vertical prism / frustum (tanks, tree crowns, rotors, pads)."""
    cx: float
    cy: float
    z0: float
    r_bot: float
    r_top: float
    h: float
    color: RGB
    n: int = 8


@dataclass
class Flat:
    """Flat polygon at height z (roads, pads, lots). pts are (x, y)."""
    pts: list[tuple[float, float]]
    z: float
    color: RGB


@dataclass
class Line:
    """3D polyline (power-line wires). width in pixels at render time."""
    pts: list[tuple[float, float, float]]
    color: RGB
    width: int = 1


Primitive = Box | Prism | Flat | Line


@dataclass
class WorldObject:
    oid: int
    cls: Optional[str]                  # class name or None (unlabeled scenery)
    parts: list[Primitive]
    # Bounding sphere for frustum culling (centre xyz, radius).
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 1.0
    # Dynamics (m/s) — zero for static objects.
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kind: str = ""                      # finer label: "water_tank", "auto", ...
    meta: dict = field(default_factory=dict)


@dataclass
class SafeZone:
    cx: float
    cy: float
    z: float          # surface height (roof top or 0 for ground)
    r: float          # clearance radius in metres
    surface_oid: int  # object id of the roof (building) or -1 for ground lots


@dataclass
class NoFlyZone:
    cx: float
    cy: float
    r: float
    name: str = "restricted"


@dataclass
class World:
    size: float                      # square side length in metres, centred on origin
    objects: list[WorldObject]
    safe_zones: list[SafeZone]
    no_fly: list[NoFlyZone]
    roads: list[tuple[float, float, float, float]]   # (x1, y1, x2, y2) rectangles
    hub: tuple[float, float, float]                  # takeoff/landing pad (x, y, z)
    lighting: dict
    seed: int = 0

    # ------------------------------------------------------------------
    def by_class(self, cls: str) -> list[WorldObject]:
        return [o for o in self.objects if o.cls == cls]

    def buildings(self) -> list[WorldObject]:
        return self.by_class("building")

    def ground_height(self, x: float, y: float) -> float:
        """Height of the tallest solid surface under (x, y) — roofs or ground."""
        best = 0.0
        for b in self.buildings():
            box = b.parts[0]
            assert isinstance(box, Box)
            if abs(x - box.cx) <= box.w / 2 and abs(y - box.cy) <= box.d / 2:
                best = max(best, box.z0 + box.h)
        return best

    def step(self, dt: float, rng: Optional[random.Random] = None) -> None:
        """Advance dynamic agents. Birds/drones wrap around the world edge."""
        half = self.size / 2
        for o in self.objects:
            vx, vy, vz = o.vel
            if vx == vy == vz == 0.0:
                continue
            dx, dy, dz = vx * dt, vy * dt, vz * dt
            for p in o.parts:
                if isinstance(p, (Box, Prism)):
                    p.cx += dx
                    p.cy += dy
                    p.z0 += dz
            cx, cy, cz = o.center
            cx, cy, cz = cx + dx, cy + dy, cz + dz
            # Wrap airborne agents so the sky never empties.
            if o.cls in ("bird", "drone"):
                wrap_x = int(cx > half) - int(cx < -half)
                wrap_y = int(cy > half) - int(cy < -half)
                if wrap_x or wrap_y:
                    sx, sy = -wrap_x * self.size, -wrap_y * self.size
                    for p in o.parts:
                        if isinstance(p, (Box, Prism)):
                            p.cx += sx
                            p.cy += sy
                    cx, cy = cx + sx, cy + sy
                # Gentle heading jitter for birds.
                if o.cls == "bird" and rng is not None and rng.random() < 0.05:
                    ang = math.atan2(vy, vx) + rng.uniform(-0.6, 0.6)
                    spd = math.hypot(vx, vy)
                    o.vel = (spd * math.cos(ang), spd * math.sin(ang), vz)
            o.center = (cx, cy, cz)


# --------------------------------------------------------------------------
# Config helpers
# --------------------------------------------------------------------------
def _c(rgb) -> RGB:
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def _jitter(rgb: RGB, rng: random.Random, amt: float = 0.06) -> RGB:
    return tuple(min(1.0, max(0.0, c + rng.uniform(-amt, amt))) for c in rgb)  # type: ignore


def _get(cfg: dict, path: str, default):
    cur = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


CLOTHES = [(0.8, 0.1, 0.1), (0.1, 0.3, 0.8), (0.95, 0.85, 0.2), (0.95, 0.95, 0.95),
           (0.15, 0.15, 0.15), (0.9, 0.45, 0.1), (0.5, 0.1, 0.5), (0.2, 0.6, 0.3)]
CAR_COLORS = [(0.85, 0.85, 0.85), (0.1, 0.1, 0.12), (0.7, 0.15, 0.15), (0.2, 0.3, 0.65),
              (0.6, 0.6, 0.62), (0.9, 0.9, 0.92)]


# --------------------------------------------------------------------------
# City generator
# --------------------------------------------------------------------------
class CityBuilder:
    def __init__(self, cfg: dict, size: Optional[float] = None, seed: int = 0):
        self.cfg = cfg
        self.rng = random.Random(seed or None)
        self.seed = seed
        self.size = float(size or _get(cfg, "area.size_meters", 160.0))
        self.objects: list[WorldObject] = []
        self.roads: list[tuple[float, float, float, float]] = []
        self.blocks: list[tuple[float, float, float, float]] = []
        self.lots: list[tuple[float, float, float, float]] = []    # open ground lots
        self.parks: list[tuple[float, float, float, float]] = []
        self.safe_zones: list[SafeZone] = []
        self._next_id = 2   # 0 = background/sky, 1 = unlabeled solid (reserved by renderer)

    # ------------------------------------------------------------------
    def _add(self, cls, parts, center, radius, vel=(0.0, 0.0, 0.0), kind="", meta=None) -> WorldObject:
        o = WorldObject(self._next_id, cls, parts, center, radius, vel, kind, meta or {})
        self._next_id += 1
        self.objects.append(o)
        return o

    # ------------------------------------------------------------------
    def build(self) -> World:
        self._layout_blocks()
        self._roads_objects()
        buildings = self._buildings()
        self._rooftop_clutter(buildings)
        self._trees()
        self._power_lines()
        self._vehicles()
        self._people(buildings)
        hub = self._hub()
        self._safe_zones(buildings)
        self._birds()
        self._drones()
        no_fly = self._no_fly()
        lighting = self._lighting()
        return World(self.size, self.objects, self.safe_zones, no_fly, self.roads, hub, lighting, self.seed)

    # ------------------------------------------------------------------
    def _layout_blocks(self) -> None:
        rng, half = self.rng, self.size / 2
        street_min = _get(self.cfg, "city.street_width_m_min", 7.0)
        street_max = _get(self.cfg, "city.street_width_m_max", 12.0)
        block_min = _get(self.cfg, "city.block_m_min", 26.0)
        block_max = _get(self.cfg, "city.block_m_max", 44.0)

        def cuts():
            edges, pos = [], -half
            while pos < half:
                sw = rng.uniform(street_min, street_max)
                edges.append(("street", pos, min(half, pos + sw)))
                pos += sw
                if pos >= half:
                    break
                bs = rng.uniform(block_min, block_max)
                edges.append(("block", pos, min(half, pos + bs)))
                pos += bs
            return edges

        xs, ys = cuts(), cuts()
        for kind_x, x1, x2 in xs:
            if kind_x == "street":
                self.roads.append((x1, -half, x2, half))
        for kind_y, y1, y2 in ys:
            if kind_y == "street":
                self.roads.append((-half, y1, half, y2))
        p_park = _get(self.cfg, "city.park_probability", 0.12)
        p_lot = _get(self.cfg, "city.open_lot_probability", 0.12)
        for kx, x1, x2 in xs:
            for ky, y1, y2 in ys:
                if kx == "block" and ky == "block" and (x2 - x1) > 8 and (y2 - y1) > 8:
                    r = rng.random()
                    if r < p_park:
                        self.parks.append((x1, y1, x2, y2))
                    elif r < p_park + p_lot:
                        self.lots.append((x1, y1, x2, y2))
                    else:
                        self.blocks.append((x1, y1, x2, y2))

    def _roads_objects(self) -> None:
        road_c = _c(_get(self.cfg, "city.road_rgb", [0.27, 0.27, 0.29]))
        for x1, y1, x2, y2 in self.roads:
            self._add(None, [Flat([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], 0.02, road_c)],
                      ((x1 + x2) / 2, (y1 + y2) / 2, 0.0), math.hypot(x2 - x1, y2 - y1) / 2, kind="road")
        for x1, y1, x2, y2 in self.parks:
            self._add(None, [Flat([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], 0.03, (0.33, 0.45, 0.22))],
                      ((x1 + x2) / 2, (y1 + y2) / 2, 0.0), math.hypot(x2 - x1, y2 - y1) / 2, kind="park")
        for x1, y1, x2, y2 in self.lots:
            self._add(None, [Flat([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], 0.03, (0.52, 0.45, 0.35))],
                      ((x1 + x2) / 2, (y1 + y2) / 2, 0.0), math.hypot(x2 - x1, y2 - y1) / 2, kind="lot")

    # ------------------------------------------------------------------
    def _buildings(self) -> list[WorldObject]:
        rng, b = self.rng, self.cfg.get("buildings", {})
        fmin, fmax = b.get("footprint_m_min", 6.0), b.get("footprint_m_max", 14.0)
        hmin, hmax = b.get("height_m_min", 4.0), b.get("height_m_max", 18.0)
        gap = b.get("min_gap_m", 2.0)
        colors = b.get("wall_color_rgb_options", [[0.75, 0.68, 0.55]])
        out: list[WorldObject] = []
        for (x1, y1, x2, y2) in self.blocks:
            placed: list[tuple[float, float, float, float]] = []
            area = (x2 - x1) * (y2 - y1)
            target = max(1, int(area / ((fmin + fmax) / 2) ** 2 * rng.uniform(0.6, 1.0)))
            for _ in range(target * 25):
                if len(placed) >= target:
                    break
                w = rng.uniform(fmin, fmax)
                d = rng.uniform(fmin, fmax)
                if w > (x2 - x1) - 1 or d > (y2 - y1) - 1:
                    continue
                cx = rng.uniform(x1 + w / 2 + 0.5, x2 - w / 2 - 0.5)
                cy = rng.uniform(y1 + d / 2 + 0.5, y2 - d / 2 - 0.5)
                if any(abs(cx - px) < (w + pw) / 2 + gap and abs(cy - py) < (d + pd) / 2 + gap
                       for px, py, pw, pd in placed):
                    continue
                placed.append((cx, cy, w, d))
                h = rng.uniform(hmin, hmax)
                # Indian storeys ~3m: snap height to floors for realism.
                h = max(3.0, round(h / 3.0) * 3.0 + 0.6)
                col = _jitter(_c(rng.choice(colors)), rng, 0.05)
                roof_col = _jitter(tuple(min(1.0, c * 1.08) for c in col), rng, 0.04)  # type: ignore
                parts: list[Primitive] = [Box(cx, cy, 0.0, w, d, h, col)]
                # Parapet strip: slightly lighter roof slab on top.
                parts.append(Box(cx, cy, h - 0.01, w - 0.4, d - 0.4, 0.02, roof_col))
                o = self._add("building", parts, (cx, cy, h / 2), math.sqrt(w * w + d * d + h * h) / 2,
                              meta={"w": w, "d": d, "h": h, "roof_clutter": []})
                out.append(o)
        return out

    def _rooftop_clutter(self, buildings: list[WorldObject]) -> None:
        rng = self.rng
        ro = self.cfg.get("rooftop_obstacles", {})
        for bo in buildings:
            box = bo.parts[0]
            assert isinstance(box, Box)
            hw, hd, top = box.w / 2 - 0.5, box.d / 2 - 0.5, box.z0 + box.h
            if hw < 0.6 or hd < 0.6:
                continue

            def spot(margin: float):
                return (box.cx + rng.uniform(-hw + margin, hw - margin),
                        box.cy + rng.uniform(-hd + margin, hd - margin))

            items: list[tuple[str, WorldObject]] = []
            # Stairwell head-room (very common on Indian flat roofs).
            if rng.random() < _get(ro, "stairwell.probability_per_roof", 0.5) and hw > 2 and hd > 2:
                sw, sd = rng.uniform(2.2, 3.2), rng.uniform(2.2, 3.2)
                x, y = spot(max(sw, sd) / 2)
                c = tuple(cc * 0.9 for cc in box.color)  # type: ignore
                items.append(("stairwell", self._add("rooftop_clutter", [Box(x, y, top, sw, sd, 2.4, c)],
                              (x, y, top + 1.2), 2.4, kind="stairwell", meta={"r": math.hypot(sw, sd) / 2})))
            wt = ro.get("water_tank")
            if wt and rng.random() < wt.get("probability_per_roof", 0.7):
                s = rng.uniform(wt.get("size_cm_min", 80), wt.get("size_cm_max", 150)) / 100
                x, y = spot(s / 2)
                col = _c(wt.get("color_rgb", [0.1, 0.25, 0.55]))
                if rng.random() < 0.25:
                    col = (0.12, 0.12, 0.12)   # black Sintex
                items.append(("water_tank", self._add("rooftop_clutter",
                              [Prism(x, y, top, s / 2, s / 2, s * 1.1, col, 10)],
                              (x, y, top + s / 2), s, kind="water_tank", meta={"r": s / 2})))
            ac = ro.get("ac_unit")
            if ac:
                for _ in range(rng.randint(ac.get("count_per_roof_min", 0), ac.get("count_per_roof_max", 3))):
                    s = ac.get("size_cm", 60) / 100
                    x, y = spot(s)
                    items.append(("ac_unit", self._add("rooftop_clutter",
                                  [Box(x, y, top, s * 1.4, s * 0.8, s, _c(ac.get("color_rgb", [0.85] * 3)),
                                       rng.choice([0.0, math.pi / 2]))],
                                  (x, y, top + s / 2), s, kind="ac_unit", meta={"r": math.hypot(1.4 * s, 0.8 * s) / 2})))
            dish = ro.get("satellite_dish")
            if dish and rng.random() < dish.get("probability_per_roof", 0.3):
                s = dish.get("size_cm", 70) / 100
                x, y = spot(s)
                items.append(("dish", self._add("rooftop_clutter",
                              [Prism(x, y, top, 0.05, 0.05, 0.8, (0.5, 0.5, 0.5), 4),
                               Prism(x, y, top + 0.8, s / 2, s / 2, 0.12, _c(dish.get("color_rgb", [0.9] * 3)), 10)],
                              (x, y, top + 0.8), s, kind="dish", meta={"r": s / 2})))
            lr = ro.get("laundry_rack")
            if lr and rng.random() < lr.get("probability_per_roof", 0.4):
                s = lr.get("size_cm", 100) / 100
                x, y = spot(s)
                cloth = rng.choice(CLOTHES)
                items.append(("laundry", self._add("rooftop_clutter",
                              [Box(x, y, top, s * 1.6, 0.15, 1.1, cloth, rng.uniform(0, math.pi))],
                              (x, y, top + 0.6), s, kind="laundry", meta={"r": s * 0.82})))
            bo.meta["roof_clutter"] = [o.oid for _, o in items]

    def _trees(self) -> None:
        rng = self.rng
        t = _get(self.cfg, "street_obstacles.tree", {})
        hmin, hmax = t.get("height_m_min", 3.0), t.get("height_m_max", 7.0)
        crown = _c(t.get("color_rgb", [0.15, 0.35, 0.1]))

        def tree(x, y):
            h = rng.uniform(hmin, hmax)
            r = rng.uniform(1.2, 2.6) * (h / 5.0) ** 0.5
            trunk_h = h * 0.35
            parts = [Prism(x, y, 0.0, 0.18, 0.15, trunk_h, (0.35, 0.25, 0.15), 6),
                     Prism(x, y, trunk_h, r * 0.75, r, (h - trunk_h) * 0.45, _jitter(crown, rng, 0.05), 8),
                     Prism(x, y, trunk_h + (h - trunk_h) * 0.45, r, r * 0.45, (h - trunk_h) * 0.55,
                           _jitter(crown, rng, 0.05), 8)]
            self._add("tree", parts, (x, y, h / 2), max(h / 2, r), meta={"r": r, "h": h})

        # Street-side trees.
        spacing_max = 1.0 / max(1e-3, _get(self.cfg, "street_obstacles.tree.density_per_sqm_max", 0.03)) ** 0.5
        for x1, y1, x2, y2 in self.roads:
            horizontal = (x2 - x1) > (y2 - y1)
            length = (x2 - x1) if horizontal else (y2 - y1)
            pos = rng.uniform(0, 8)
            while pos < length:
                if rng.random() < 0.55:
                    side = rng.choice([0, 1])
                    if horizontal:
                        x, y = x1 + pos, (y1 + 0.8) if side == 0 else (y2 - 0.8)
                    else:
                        x, y = (x1 + 0.8) if side == 0 else (x2 - 0.8), y1 + pos
                    tree(x, y)
                pos += rng.uniform(6, max(8, spacing_max * 1.5))
        # Park trees (dense).
        for x1, y1, x2, y2 in self.parks:
            n = int((x2 - x1) * (y2 - y1) / rng.uniform(25, 45))
            for _ in range(n):
                tree(rng.uniform(x1 + 1, x2 - 1), rng.uniform(y1 + 1, y2 - 1))
        # A few trees in lots and between buildings.
        for x1, y1, x2, y2 in self.lots:
            for _ in range(rng.randint(0, 3)):
                tree(rng.uniform(x1 + 1, x2 - 1), rng.uniform(y1 + 1, y2 - 1))

    def _power_lines(self) -> None:
        rng = self.rng
        p = _get(self.cfg, "city.power_line_probability_per_street", 0.45)
        for x1, y1, x2, y2 in self.roads:
            if rng.random() > p:
                continue
            horizontal = (x2 - x1) > (y2 - y1)
            length = (x2 - x1) if horizontal else (y2 - y1)
            side_off = 0.3
            pole_h = rng.uniform(8.0, 10.5)
            poles = []
            pos = rng.uniform(0, 10)
            while pos < length:
                if horizontal:
                    poles.append((x1 + pos, y1 + side_off))
                else:
                    poles.append((x1 + side_off, y1 + pos))
                pos += rng.uniform(25, 35)
            for (ax, ay), (bx, by) in zip(poles, poles[1:]):
                wires = []
                for k, dz in enumerate((0.0, -0.6, -1.2)):
                    off = (k - 1) * 0.45
                    ox, oy = (0.0, off) if horizontal else (off, 0.0)
                    sag = 0.6
                    pts = []
                    for s in range(9):
                        t = s / 8
                        z = pole_h + dz - sag * 4 * t * (1 - t)
                        pts.append((ax + (bx - ax) * t + ox, ay + (by - ay) * t + oy, z))
                    wires.append(Line(pts, (0.08, 0.08, 0.08), 1))
                parts: list[Primitive] = [Prism(ax, ay, 0.0, 0.14, 0.11, pole_h + 0.3, (0.55, 0.55, 0.52), 6)] + wires
                cx, cy = (ax + bx) / 2, (ay + by) / 2
                self._add("power_line", parts, (cx, cy, pole_h / 2),
                          math.hypot(bx - ax, by - ay) / 2 + 2, meta={"a": (ax, ay), "b": (bx, by), "h": pole_h})

    def _vehicles(self) -> None:
        rng = self.rng
        v = _get(self.cfg, "street_obstacles.vehicle", {})
        dmin, dmax = v.get("density_per_sqm_min", 0.005), v.get("density_per_sqm_max", 0.02)
        colors = v.get("color_rgb_options", CAR_COLORS)
        for x1, y1, x2, y2 in self.roads:
            horizontal = (x2 - x1) > (y2 - y1)
            area = (x2 - x1) * (y2 - y1)
            placed_v: list[tuple[float, float, float]] = []
            for _ in range(int(area * rng.uniform(dmin, dmax) * 0.9)):
                kind = rng.choices(["car", "auto", "bike", "truck"], [0.45, 0.25, 0.25, 0.05])[0]
                L, W, H = {"car": (4.2, 1.8, 1.5), "auto": (2.7, 1.4, 1.75),
                           "bike": (1.9, 0.7, 1.2), "truck": (7.5, 2.4, 3.2)}[kind]
                if kind == "auto":
                    col = rng.choice([(0.95, 0.8, 0.1), (0.15, 0.55, 0.2)])
                elif kind == "bike":
                    col = rng.choice([(0.1, 0.1, 0.1), (0.7, 0.1, 0.1), (0.2, 0.2, 0.6)])
                else:
                    col = _c(rng.choice(colors)) if colors else rng.choice(CAR_COLORS)
                if horizontal:
                    x, y, yaw = rng.uniform(x1, x2), rng.uniform(y1 + W, y2 - W), 0.0
                else:
                    x, y, yaw = rng.uniform(x1 + W, x2 - W), rng.uniform(y1, y2), math.pi / 2
                if any(math.hypot(x - px, y - py) < (L + pl) / 2 + 0.6 for px, py, pl in placed_v):
                    continue
                placed_v.append((x, y, L))
                parts = [Box(x, y, 0.0, L, W, H * 0.6, col, yaw),
                         Box(x, y, H * 0.6, L * 0.55, W * 0.9, H * 0.4,
                             tuple(c * 0.8 for c in col), yaw)]  # type: ignore
                self._add("vehicle", parts, (x, y, H / 2), L / 2 + 0.5, kind=kind)

    def _people(self, buildings: list[WorldObject]) -> None:
        rng = self.rng
        dens = _get(self.cfg, "agents.people_per_100m_road", 6.0)

        def person(x, y, z0):
            parts = [Box(x, y, z0, 0.5, 0.35, 1.05, rng.choice(CLOTHES), rng.uniform(0, math.pi)),
                     Box(x, y, z0 + 1.05, 0.42, 0.3, 0.45, (0.2, 0.15, 0.1), rng.uniform(0, math.pi))]
            self._add("person", parts, (x, y, z0 + 0.85), 1.0, meta={"r": 0.4})

        for x1, y1, x2, y2 in self.roads:
            length = max(x2 - x1, y2 - y1)
            for _ in range(int(length / 100 * dens * rng.uniform(0.4, 1.4))):
                person(rng.uniform(x1, x2), rng.uniform(y1, y2), 0.0)
        for x1, y1, x2, y2 in self.parks + self.lots:
            for _ in range(rng.randint(0, 6)):
                person(rng.uniform(x1 + 1, x2 - 1), rng.uniform(y1 + 1, y2 - 1), 0.0)
        # People on rooftops — critical for landing safety.
        p_roof = _get(self.cfg, "agents.rooftop_person_probability", 0.12)
        for bo in buildings:
            if rng.random() < p_roof:
                box = bo.parts[0]
                assert isinstance(box, Box)
                for _ in range(rng.randint(1, 2)):
                    person(box.cx + rng.uniform(-box.w / 2 + 0.6, box.w / 2 - 0.6),
                           box.cy + rng.uniform(-box.d / 2 + 0.6, box.d / 2 - 0.6), box.z0 + box.h)
                    bo.meta.setdefault("roof_people", []).append(self.objects[-1].oid)

    def _birds(self) -> None:
        rng, half = self.rng, self.size / 2
        lo, hi = _get(self.cfg, "agents.birds_min", 4), _get(self.cfg, "agents.birds_max", 30)
        n = rng.randint(lo, hi)
        made = 0
        while made < n:
            flock = rng.random() < 0.35
            k = rng.randint(4, 10) if flock else 1
            cx, cy, cz = rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(5, 60)
            ang, spd = rng.uniform(0, 2 * math.pi), rng.uniform(5, 13)
            for _ in range(k):
                x = cx + (rng.uniform(-6, 6) if flock else 0)
                y = cy + (rng.uniform(-6, 6) if flock else 0)
                z = cz + (rng.uniform(-2, 2) if flock else 0)
                col = rng.choice([(0.08, 0.08, 0.08), (0.45, 0.45, 0.5), (0.55, 0.4, 0.25)])
                span = rng.uniform(0.55, 1.1)
                parts = [Box(x, y, z, 0.32, 0.12, 0.1, col, ang),
                         Box(x, y, z + 0.04, 0.16, span, 0.025, col, ang)]
                self._add("bird", parts, (x, y, z), span / 2 + 0.2,
                          vel=(spd * math.cos(ang), spd * math.sin(ang), rng.uniform(-0.3, 0.3)))
                made += 1

    def _drones(self) -> None:
        rng, half = self.rng, self.size / 2
        lo, hi = _get(self.cfg, "agents.drones_min", 0), _get(self.cfg, "agents.drones_max", 4)
        for _ in range(rng.randint(lo, hi)):
            x, y, z = rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(15, 80)
            ang, spd = rng.uniform(0, 2 * math.pi), rng.uniform(4, 14)
            body = rng.choice([(0.15, 0.15, 0.15), (0.9, 0.9, 0.9), (0.85, 0.3, 0.1)])
            s = rng.uniform(0.7, 1.4)       # size scale (small quads to delivery drones)
            parts: list[Primitive] = [Box(x, y, z, 0.35 * s, 0.35 * s, 0.14 * s, body, ang),
                                      Box(x, y, z + 0.04 * s, 0.95 * s, 0.06 * s, 0.03 * s, (0.2, 0.2, 0.2), ang + math.pi / 4),
                                      Box(x, y, z + 0.04 * s, 0.95 * s, 0.06 * s, 0.03 * s, (0.2, 0.2, 0.2), ang - math.pi / 4)]
            for k in range(4):
                a = ang + math.pi / 4 + k * math.pi / 2
                rx, ry = x + 0.42 * s * math.cos(a), y + 0.42 * s * math.sin(a)
                parts.append(Prism(rx, ry, z + 0.08 * s, 0.17 * s, 0.17 * s, 0.015, (0.35, 0.35, 0.38), 10))
            if rng.random() < 0.4:   # delivery drone with a parcel
                parts.append(Box(x, y, z - 0.3 * s, 0.3 * s, 0.25 * s, 0.25 * s, (0.6, 0.45, 0.25), ang))
            self._add("drone", parts, (x, y, z), 0.7 * s,
                      vel=(spd * math.cos(ang), spd * math.sin(ang), rng.uniform(-0.5, 0.5)))

    # ------------------------------------------------------------------
    def _hub(self) -> tuple[float, float, float]:
        """Takeoff pad: centre of an open lot if any, else a street corner."""
        rng = self.rng
        if self.lots:
            x1, y1, x2, y2 = rng.choice(self.lots)
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
        else:
            x1, y1, x2, y2 = self.roads[0]
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
        self._add(None, [Prism(x, y, 0.0, 2.2, 2.2, 0.06, (0.92, 0.92, 0.92), 16),
                         Box(x, y, 0.06, 2.0, 0.35, 0.01, (0.9, 0.2, 0.15))],
                  (x, y, 0.0), 2.5, kind="hub_pad")
        return (x, y, 0.0)

    def _safe_zones(self, buildings: list[WorldObject]) -> None:
        """One clearance-peak zone per roof and per open lot (learnable target)."""
        lz = self.cfg.get("landing_zone", {})
        r_min = lz.get("min_clear_radius_m", 1.5)
        r_cap = lz.get("max_zone_radius_m", 4.0)
        by_id = {o.oid: o for o in self.objects}

        def obstacles_on(ids):
            out = []
            for i in ids:
                o = by_id[i]
                out.append((o.center[0], o.center[1], o.meta.get("r", o.radius)))
            return out

        for bo in buildings:
            box = bo.parts[0]
            assert isinstance(box, Box)
            obs = obstacles_on(bo.meta.get("roof_clutter", []) + bo.meta.get("roof_people", []))
            z = self._clearance_peak(box.cx, box.cy, box.w / 2 - 0.3, box.d / 2 - 0.3, obs)
            if z and z[2] >= r_min:
                self.safe_zones.append(SafeZone(z[0], z[1], box.z0 + box.h, min(z[2], r_cap), bo.oid))

        ground_obs = [(o.center[0], o.center[1], o.meta.get("r", o.radius))
                      for o in self.objects if o.cls in ("tree", "person", "vehicle")]
        for x1, y1, x2, y2 in self.lots:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            near = [ob for ob in ground_obs if x1 - 4 < ob[0] < x2 + 4 and y1 - 4 < ob[1] < y2 + 4]
            z = self._clearance_peak(cx, cy, (x2 - x1) / 2 - 0.5, (y2 - y1) / 2 - 0.5, near)
            if z and z[2] >= r_min:
                self.safe_zones.append(SafeZone(z[0], z[1], 0.0, min(z[2], r_cap), -1))

    @staticmethod
    def _clearance_peak(cx, cy, hw, hd, obstacles, grid: float = 0.25):
        if hw <= 0 or hd <= 0:
            return None
        best_c, best = -1.0, (cx, cy)
        nx, ny = int(2 * hw / grid) + 1, int(2 * hd / grid) + 1
        for i in range(nx):
            lx = -hw + i * grid
            for j in range(ny):
                ly = -hd + j * grid
                c = min(hw - abs(lx), hd - abs(ly))
                if c <= best_c:
                    continue
                wx, wy = cx + lx, cy + ly
                for ox, oy, orr in obstacles:
                    d = math.hypot(wx - ox, wy - oy) - orr
                    if d < c:
                        c = d
                        if c <= best_c:
                            break
                if c > best_c:
                    best_c, best = c, (wx, wy)
        return (best[0], best[1], best_c)

    def _no_fly(self) -> list[NoFlyZone]:
        rng, half = self.rng, self.size / 2
        out = []
        for _ in range(rng.randint(0, _get(self.cfg, "city.no_fly_zones_max", 2))):
            out.append(NoFlyZone(rng.uniform(-half * 0.7, half * 0.7), rng.uniform(-half * 0.7, half * 0.7),
                                 rng.uniform(12, 25), rng.choice(["school", "temple", "hospital helipad", "govt office"])))
        return out

    def _lighting(self) -> dict:
        rng = self.rng
        L = self.cfg.get("lighting", {})
        elev = math.radians(rng.uniform(L.get("sun_elevation_deg_min", 25), L.get("sun_elevation_deg_max", 80)))
        azim = rng.uniform(0, 2 * math.pi)
        return {
            "sun_dir": (math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)),
            "strength": rng.uniform(0.85, 1.15),
            "haze": rng.uniform(L.get("haze_density_min", 0.0), L.get("haze_density_max", 0.3)),
            "ground_rgb": _c(_get(self.cfg, "area.ground_rgb", [0.42, 0.36, 0.3])),
        }


def build_world(cfg: dict, size: Optional[float] = None, seed: int = 0) -> World:
    """Convenience: build a procedural city world from a scene config dict."""
    return CityBuilder(cfg, size=size, seed=seed).build()
