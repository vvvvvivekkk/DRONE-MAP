"""
Mission simulator — a full delivery flight in a SkyMap city.

    HUB --takeoff--> cruise (3D route) --descend--> find landing spot (nadir camera)
        --land/drop--> ascend --> cruise home --> land at hub

Live perception runs on the drone's forward camera during cruise and on the
downward camera during landing:
  * oracle mode — reads the renderer's ID buffer (perfect detection, but only
    of what is actually VISIBLE; occlusion is respected). Good for testing the
    planner/stack logic before a model exists.
  * yolo mode   — runs a trained Ultralytics model on the rendered frame and
    estimates range from box size. This is the real perception path.

Detected airborne hazards (birds, other drones) are stamped into the dynamic
layer of the occupancy map; if the remaining route intersects them, the
planner re-routes from the drone's current position.

Outputs (in out_dir): mission_log.json, map.png, frames/*.jpg, mission.gif
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .camera import Camera
from .classes import CLASS_COLORS, CLASSES, TYPICAL_SIZE_M
from .occupancy import OccupancyMap, build_occupancy
from .planner import free_above, path_blocked, plan_path
from .render import Renderer
from .tracking import HazardTracker
from .world import Box, Prism, World, WorldObject, build_world


# --------------------------------------------------------------------------
@dataclass
class MissionConfig:
    world_size: float = 300.0
    seed: int = 7
    res: float = 2.0
    margin_m: float = 3.0
    ceiling_m: float = 90.0
    cruise_alt_m: float = 35.0
    speed_mps: float = 10.0
    climb_mps: float = 3.0
    dt: float = 0.5
    perception: str = "oracle"            # "oracle" | "yolo"
    weights: Optional[str] = None
    conf: float = 0.3
    imgsz: int = 640
    hfov_deg: float = 110.0               # wide-angle perception camera (delivery drones use wide/multi-cam)
    detect_range_m: float = 90.0
    hazard_radius_m: float = 6.0
    hazard_ttl_s: float = 4.0
    lookahead_m: float = 70.0
    replan_weight: float = 1.5
    replan: bool = True                   # False = fly the first route blindly (baseline for the report)
    tracking: bool = True                 # link YOLO detections over time -> velocity -> predicted no-go tubes
    encounters: int = 3                   # birds/drones scheduled to cross the route
    approach_height_m: float = 12.0       # hover height above roof before landing
    drop_time_s: float = 3.0
    frame_every: int = 2                  # save a frame every N steps
    max_steps: int = 2000
    gif: bool = True


@dataclass
class Event:
    t: float
    phase: str
    kind: str
    detail: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
class Perception:
    """Wraps oracle or YOLO detection for a rendered frame."""

    def __init__(self, cfg: MissionConfig):
        self.cfg = cfg
        self.model = None
        if cfg.perception == "yolo":
            if not cfg.weights:
                raise ValueError("perception=yolo requires --weights")
            from ultralytics import YOLO
            self.model = YOLO(cfg.weights)

    def detect(self, world: World, cam: Camera, res) -> list[dict]:
        """Return [{cls, conf, bbox(px), pos(world xyz estimate), oid?}]"""
        out = []
        if self.model is None:
            by_id = {o.oid: o for o in world.objects}
            for oid, (cls, bb, px) in res.visible.items():
                o = by_id.get(oid)
                if o is None:
                    continue
                pos = np.asarray(o.center, float)
                rng_m = float(np.linalg.norm(pos - cam.C))
                if rng_m > self.cfg.detect_range_m and cls not in ("building",):
                    continue
                # Small range noise, like a monocular estimate.
                pos = cam.C + (pos - cam.C) * (1 + random.uniform(-0.06, 0.06))
                out.append({"cls": cls, "conf": 1.0, "bbox": bb, "pos": pos, "oid": oid, "vel": o.vel})
            for zi, bb in res.zones:
                z = world.safe_zones[zi]
                out.append({"cls": "safe_landing", "conf": 1.0, "bbox": bb,
                            "pos": np.array([z.cx, z.cy, z.z]), "zone": zi})
            return out

        r = self.model.predict(np.asarray(res.image), imgsz=self.cfg.imgsz, conf=self.cfg.conf, verbose=False)[0]
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            cls = CLASSES[int(b.cls[0])]
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            ray = cam.ray(u, v)
            if cls == "safe_landing":
                pos = None   # resolved later by intersecting the ray with the roof plane
            else:
                size_px = max(x2 - x1, y2 - y1, 1.0)
                dist = cam.fx * TYPICAL_SIZE_M.get(cls, 1.0) / size_px
                pos = cam.C + ray * dist
                if dist > self.cfg.detect_range_m:
                    continue
            out.append({"cls": cls, "conf": float(b.conf[0]), "bbox": (int(x1), int(y1), int(x2), int(y2)),
                        "pos": pos, "ray": ray})
        return out


# --------------------------------------------------------------------------
class MissionSim:
    def __init__(self, cfg: MissionConfig, scene_cfg: dict, out_dir: Path):
        self.cfg = cfg
        self.out = Path(out_dir)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(cfg.seed)
        random.seed(cfg.seed)
        self.world: World = build_world(scene_cfg, size=cfg.world_size, seed=cfg.seed)
        self.om: OccupancyMap = build_occupancy(self.world, cfg.res, cfg.ceiling_m, 0.0, cfg.margin_m)
        self.renderer = Renderer(label_max_dist=cfg.detect_range_m + 40)
        self.perception = Perception(cfg)
        self.events: list[Event] = []
        self.t = 0.0
        self.step_i = 0
        self.frame_paths: list[Path] = []
        self.traj: list[tuple[float, float, float, str]] = []
        self.planned_paths: list[list] = []
        self.hazard_marks: list[tuple[float, float, str]] = []
        self.detections_count: dict[str, int] = {c: 0 for c in CLASSES}
        self.min_sep: dict[str, float] = {"bird": 1e9, "drone": 1e9}
        self.collisions = 0
        self.replans = 0
        self.tracker = HazardTracker() if cfg.tracking else None
        self.phase = "init"
        self._minimap_base: Optional[Image.Image] = None

        self.hub = self.world.hub
        self.dest_zone, self.dest_building = self._choose_destination()

    # ------------------------------------------------------------------
    def log(self, kind: str, **detail) -> None:
        self.events.append(Event(round(self.t, 2), self.phase, kind, detail))

    def _choose_destination(self):
        """Customer = a rooftop safe zone far from the hub, reachable from above."""
        hx, hy, _ = self.hub
        cands = [z for z in self.world.safe_zones if z.surface_oid >= 0]
        cands.sort(key=lambda z: -math.hypot(z.cx - hx, z.cy - hy))
        for z in cands[: max(5, len(cands) // 3)]:
            if free_above(self.om, z.cx, z.cy, z.z + self.cfg.approach_height_m) is not None:
                b = next(o for o in self.world.objects if o.oid == z.surface_oid)
                return z, b
        z = cands[0]
        return z, next(o for o in self.world.objects if o.oid == z.surface_oid)

    # ------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        t_wall = time.time()
        hx, hy, hz = self.hub
        dz = self.dest_zone
        self.pos = np.array([hx, hy, hz + 0.3])
        self.yaw = 0.0
        self.package = True
        self.log("mission_start", hub=[hx, hy], destination=[dz.cx, dz.cy, dz.z],
                 destination_building=self.dest_building.oid)

        # 1) Takeoff
        self.phase = "takeoff"
        safe_alt = free_above(self.om, hx, hy, max(hz + 12, 12.0))
        if safe_alt is None:
            return self._finish(t_wall, success=False, reason="no free airspace above the hub")
        self._vertical_to(safe_alt)

        # 2) Cruise out
        z_app = free_above(self.om, dz.cx, dz.cy, dz.z + cfg.approach_height_m)
        if z_app is None:
            return self._finish(t_wall, success=False, reason="no free airspace above the destination")
        approach = (dz.cx, dz.cy, z_app)
        self.phase = "cruise_out"
        if not self._cruise_to(approach, schedule_encounters=True):
            return self._finish(t_wall, success=False, reason="cruise_out failed")

        # 3) Find landing spot + land + drop
        self.phase = "landing"
        spot = self._find_landing_spot(dz.z)
        if spot is None:
            self.log("landing_aborted", reason="no safe spot found")
            self.phase = "cruise_home"
        else:
            self._horizontal_to(spot[0], spot[1], self.pos[2])
            self._vertical_to(spot[2] + 0.4)
            self.phase = "drop"
            self.log("package_dropped", at=[round(spot[0], 2), round(spot[1], 2), round(spot[2], 2)],
                     error_to_zone_m=round(math.hypot(spot[0] - dz.cx, spot[1] - dz.cy), 2))
            self.package = False
            for _ in range(int(cfg.drop_time_s / cfg.dt)):
                self._tick(perceive=False)
            self.phase = "ascend"
            z_up = free_above(self.om, self.pos[0], self.pos[1], dz.z + cfg.approach_height_m)
            self._vertical_to(z_up if z_up is not None else float(self.pos[2]) + cfg.approach_height_m)

        # 4) Cruise home
        self.phase = "cruise_home"
        home_approach = (hx, hy, safe_alt)
        if not self._cruise_to(home_approach, schedule_encounters=True):
            return self._finish(t_wall, success=False, reason="cruise_home failed")

        # 5) Land at hub
        self.phase = "land_home"
        self._vertical_to(hz + 0.3)
        self.log("landed_home")
        return self._finish(t_wall, success=not self.package and self.collisions == 0)

    # ------------------------------------------------------------------
    # Motion primitives
    # ------------------------------------------------------------------
    def _vertical_to(self, z_target: float) -> None:
        while abs(self.pos[2] - z_target) > 0.05 and self.step_i < self.cfg.max_steps:
            step = math.copysign(min(self.cfg.climb_mps * self.cfg.dt, abs(z_target - self.pos[2])),
                                 z_target - self.pos[2])
            self.pos[2] += step
            cruising = self.phase.startswith("cruise")
            self._tick(perceive=self.phase in ("landing",) or cruising, nadir=not cruising)

    def _horizontal_to(self, x: float, y: float, z: float) -> None:
        target = np.array([x, y, z])
        while np.linalg.norm(target - self.pos) > 0.05 and self.step_i < self.cfg.max_steps:
            d = target - self.pos
            n = np.linalg.norm(d)
            self.pos = self.pos + d / n * min(n, 2.0 * self.cfg.dt)
            self._tick(perceive=False, nadir=True)

    def _cruise_to(self, goal, schedule_encounters: bool = False) -> bool:
        cfg = self.cfg
        res = plan_path(self.om, tuple(self.pos), goal, cfg.cruise_alt_m)
        if not res.ok:
            self.log("plan_failed", reason=res.reason)
            return False
        path = list(res.waypoints)
        self.planned_paths.append(list(path))
        self.log("route_planned", waypoints=len(path), length_m=round(res.length_m, 1),
                 ms=round(res.ms), expansions=res.expansions)
        if schedule_encounters and cfg.encounters > 0:
            self._schedule_encounters(path)
        wp = 1
        while wp < len(path) and self.step_i < cfg.max_steps:
            target = np.asarray(path[wp])
            d = target - self.pos
            n = float(np.linalg.norm(d))
            if n < 0.5:
                wp += 1
                continue
            if abs(d[0]) + abs(d[1]) > 0.5:
                self.yaw = math.atan2(d[1], d[0])
            self.pos = self.pos + d / n * min(n, cfg.speed_mps * cfg.dt)
            hazards = self._tick(perceive=True)
            if hazards and cfg.replan:
                blocked_at = path_blocked(self.om, path, wp, cfg.lookahead_m, start_point=tuple(self.pos))
                if blocked_at is not None:
                    rp = plan_path(self.om, tuple(self.pos), goal, cfg.cruise_alt_m,
                                   heuristic_weight=cfg.replan_weight)
                    if rp.ok:
                        self.replans += 1
                        path, wp = list(rp.waypoints), 1
                        self.planned_paths.append(list(path))
                        self.log("replanned", reason=[h["cls"] for h in hazards],
                                 at=[round(float(v), 1) for v in self.pos], new_length_m=round(rp.length_m, 1),
                                 ms=round(rp.ms))
                    else:
                        # Boxed in: evasive climb (if the map allows), then re-route.
                        z_new = free_above(self.om, float(self.pos[0]), float(self.pos[1]), float(self.pos[2]) + 4.0,
                                           float(self.pos[2]) + 10.0)
                        self.log("evasive_climb" if z_new else "hold", reason=rp.reason,
                                 to_alt=round(z_new, 1) if z_new else None)
                        if z_new:
                            saved = self.phase
                            self._vertical_to(z_new)
                            self.phase = saved
                        else:
                            for _ in range(4):
                                self._tick(perceive=True)
                        rp = plan_path(self.om, tuple(self.pos), goal, cfg.cruise_alt_m,
                                       heuristic_weight=cfg.replan_weight)
                        if rp.ok:
                            self.replans += 1
                            path, wp = list(rp.waypoints), 1
                            self.planned_paths.append(list(path))
        return np.linalg.norm(np.asarray(goal) - self.pos) < 1.5

    # ------------------------------------------------------------------
    def _schedule_encounters(self, path) -> None:
        """Steer a few birds/drones so they cross the planned route ahead of us."""
        cfg = self.cfg
        pts = np.asarray(path, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = float(seg.sum())
        if total < 40:
            return
        air = [o for o in self.world.objects if o.cls in ("bird", "drone")]
        self.rng.shuffle(air)
        for k in range(min(cfg.encounters, len(air))):
            s_along = total * (k + 1) / (cfg.encounters + 1)
            i = int(np.searchsorted(np.cumsum(seg), s_along))
            i = min(i, len(seg) - 1)
            frac = (s_along - (np.cumsum(seg)[i] - seg[i])) / max(seg[i], 1e-6)
            P = pts[i] + (pts[i + 1] - pts[i]) * frac
            t_arrive = s_along / cfg.speed_mps
            o = air[k]
            spd = math.hypot(o.vel[0], o.vel[1]) or 8.0
            d = pts[i + 1] - pts[i]
            perp = np.array([-d[1], d[0], 0.0])
            perp /= (np.linalg.norm(perp) or 1.0)
            if self.rng.random() < 0.5:
                perp = -perp
            v = -perp * spd
            start = P + perp * spd * t_arrive
            start[2] = P[2] + self.rng.uniform(-1.5, 1.5)
            delta = start - np.asarray(o.center)
            for p in o.parts:
                if isinstance(p, (Box, Prism)):
                    p.cx += float(delta[0]); p.cy += float(delta[1]); p.z0 += float(delta[2])
            o.center = tuple(float(c) for c in start)
            o.vel = (float(v[0]), float(v[1]), 0.0)
            self.log("encounter_scheduled", cls=o.cls, oid=o.oid, crossing=[round(float(c), 1) for c in P],
                     eta_s=round(t_arrive, 1))

    # ------------------------------------------------------------------
    def _tick(self, perceive: bool, nadir: bool = False) -> list[dict]:
        cfg = self.cfg
        self.world.step(cfg.dt, self.rng)
        self.om.decay(cfg.dt)
        self.t += cfg.dt
        self.step_i += 1
        self.traj.append((float(self.pos[0]), float(self.pos[1]), float(self.pos[2]), self.phase))
        self._safety_check()

        hazards: list[dict] = []
        need_frame = self.step_i % cfg.frame_every == 0
        if not (perceive or need_frame):
            return hazards
        pitch = -math.pi / 2 if nadir else math.radians(-8)
        cam = Camera(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]) + 0.2, self.yaw, pitch,
                     cfg.imgsz, cfg.imgsz, cfg.hfov_deg)
        res = self.renderer.render(self.world, cam, self.rng, label_safe_zones=nadir)
        dets = self.perception.detect(self.world, cam, res) if perceive or need_frame else []
        for d in dets:
            self.detections_count[d["cls"]] = self.detections_count.get(d["cls"], 0) + 1
        if self.tracker is not None and self.perception.model is not None and not nadir:
            self.tracker.update(dets, self.t, cam.C)
        if perceive and not nadir:
            for d in dets:
                if d["cls"] in ("bird", "drone") and d.get("pos") is not None:
                    p = np.asarray(d["pos"], float)
                    # Predict ~1.5 s ahead along observed velocity (oracle knows it;
                    # YOLO mode stamps a larger static sphere instead).
                    # (YOLO + tracker: velocity comes from the tracker, a bit noisier -> 1.15x radius)
                    vel = np.asarray(d.get("vel") or (0, 0, 0), float)
                    if d.get("vel") is None:
                        r = cfg.hazard_radius_m * 1.4
                    elif "tid" in d:
                        r = cfg.hazard_radius_m * 1.15
                    else:
                        r = cfg.hazard_radius_m
                    for tau in (0.0, 0.75, 1.5, 2.25, 3.0):
                        q = p + vel * tau
                        self.om.stamp_dynamic(float(q[0]), float(q[1]), float(q[2]), r, cfg.hazard_ttl_s)
                    hazards.append(d)
                    self.hazard_marks.append((float(p[0]), float(p[1]), d["cls"]))
        if need_frame:
            self._save_frame(res.image, dets, nadir)
        self._last_dets = dets
        return hazards

    def _safety_check(self) -> None:
        if self.om.static[self.om.to_index(*self.pos)] if self.om.in_bounds(*self.om.to_index(*self.pos)) else False:
            if self.phase not in ("takeoff", "land_home", "drop", "landing", "ascend"):
                self.collisions += 1
                self.log("collision_static", at=[round(float(v), 1) for v in self.pos])
        for o in self.world.objects:
            if o.cls in ("bird", "drone"):
                d = float(np.linalg.norm(np.asarray(o.center) - self.pos))
                if d < self.min_sep[o.cls]:
                    self.min_sep[o.cls] = d
                if d < 0.9:
                    self.collisions += 1
                    self.log("collision_" + o.cls, oid=o.oid, dist=round(d, 2))

    # ------------------------------------------------------------------
    def _find_landing_spot(self, roof_z: float):
        """Hover over the destination, look down, pick a safe zone."""
        dz = self.dest_zone
        for attempt in range(4):
            cam = Camera(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]), self.yaw + attempt * math.pi / 2,
                         -math.pi / 2, self.cfg.imgsz, self.cfg.imgsz, self.cfg.hfov_deg)
            res = self.renderer.render(self.world, cam, self.rng, label_safe_zones=True)
            dets = self.perception.detect(self.world, cam, res)
            self._save_frame(res.image, dets, True, force=True)
            zones = [d for d in dets if d["cls"] == "safe_landing"]
            people = [d for d in dets if d["cls"] == "person"]
            best, best_score = None, -1e9
            for d in zones:
                if d.get("pos") is None and d.get("ray") is not None:
                    ray = d["ray"]
                    if ray[2] >= -1e-3:
                        continue
                    tz = (roof_z - cam.C[2]) / ray[2]
                    d["pos"] = cam.C + ray * tz
                p = np.asarray(d["pos"], float)
                # Must be on (or very near) the customer's roof per the MAP.
                on_roof = abs(self.world.ground_height(p[0], p[1]) - roof_z) < 0.8
                if not on_roof:
                    continue
                too_close_person = any(
                    np.linalg.norm(np.asarray(q["pos"])[:2] - p[:2]) < 2.0 for q in people if q.get("pos") is not None)
                if too_close_person:
                    continue
                score = d["conf"] - 0.05 * math.hypot(p[0] - dz.cx, p[1] - dz.cy)
                if score > best_score:
                    best, best_score = p, score
            if best is not None:
                self.log("landing_spot_found", attempt=attempt + 1, spot=[round(float(v), 2) for v in best],
                         candidates=len(zones), people_seen=len(people))
                return (float(best[0]), float(best[1]), float(roof_z))
            self.log("landing_spot_retry", attempt=attempt + 1, candidates=len(zones))
            for _ in range(2):
                self._tick(perceive=False, nadir=True)
        return None

    # ------------------------------------------------------------------
    # Visual outputs
    # ------------------------------------------------------------------
    def _minimap(self, size: int = 320) -> Image.Image:
        if self._minimap_base is None:
            self._minimap_base = self._draw_map(size, with_paths=False)
        img = self._minimap_base.copy()
        d = ImageDraw.Draw(img)
        s = size / self.world.size
        half = self.world.size / 2

        def P(x, y):
            return ((x + half) * s, (half - y) * s)

        if self.planned_paths:
            d.line([P(p[0], p[1]) for p in self.planned_paths[-1]], fill=(80, 170, 255), width=2)
        if len(self.traj) > 1:
            d.line([P(t[0], t[1]) for t in self.traj], fill=(255, 220, 0), width=2)
        for o in self.world.objects:
            if o.cls in ("bird", "drone"):
                x, y = P(o.center[0], o.center[1])
                c = CLASS_COLORS[o.cls]
                d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=c)
        x, y = P(self.pos[0], self.pos[1])
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 40, 40), outline=(255, 255, 255))
        return img

    def _draw_map(self, size: int, with_paths: bool = True) -> Image.Image:
        W = size
        img = Image.new("RGB", (W, W), (58, 52, 46))
        d = ImageDraw.Draw(img, "RGBA")
        s = W / self.world.size
        half = self.world.size / 2

        def P(x, y):
            return ((x + half) * s, (half - y) * s)

        for x1, y1, x2, y2 in self.world.roads:
            d.rectangle([P(x1, y2), P(x2, y1)], fill=(80, 80, 84))
        hmax = max((o.parts[0].h for o in self.world.buildings()), default=1.0)
        for o in self.world.objects:
            if o.cls == "building":
                b = o.parts[0]
                t = b.h / hmax
                c = (int(120 + 120 * t), int(110 + 90 * t), int(150 + 80 * t))
                d.rectangle([P(b.cx - b.w / 2, b.cy + b.d / 2), P(b.cx + b.w / 2, b.cy - b.d / 2)], fill=c)
            elif o.cls == "tree":
                x, y = P(o.center[0], o.center[1])
                r = max(1.0, o.meta.get("r", 1.5) * s)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(50, 120, 50))
            elif o.cls == "power_line":
                a, b = o.meta["a"], o.meta["b"]
                d.line([P(*a), P(*b)], fill=(230, 230, 230), width=1)
        for nfz in self.world.no_fly:
            x, y = P(nfz.cx, nfz.cy)
            r = nfz.r * s
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 40, 40, 60), outline=(255, 60, 60), width=2)
        hx, hy = P(self.hub[0], self.hub[1])
        d.rectangle([hx - 4, hy - 4, hx + 4, hy + 4], fill=(255, 255, 255), outline=(0, 0, 0))
        zx, zy = P(self.dest_zone.cx, self.dest_zone.cy)
        d.ellipse([zx - 5, zy - 5, zx + 5, zy + 5], outline=(40, 255, 120), width=2)
        if with_paths:
            for i, path in enumerate(self.planned_paths):
                col = (80, 170, 255, 255) if i == 0 else (180, 120, 255, 200)
                d.line([P(p[0], p[1]) for p in path], fill=col, width=1)
            phase_col = {"cruise_out": (255, 220, 0), "cruise_home": (255, 140, 0)}
            for a, b in zip(self.traj, self.traj[1:]):
                d.line([P(a[0], a[1]), P(b[0], b[1])], fill=phase_col.get(b[3], (255, 255, 255)), width=2)
            for x, y, cls in self.hazard_marks[::3]:
                px, py = P(x, y)
                d.ellipse([px - 2, py - 2, px + 2, py + 2], outline=CLASS_COLORS[cls])
            for e in self.events:
                if e.kind == "replanned":
                    px, py = P(e.detail["at"][0], e.detail["at"][1])
                    d.line([px - 5, py - 5, px + 5, py + 5], fill=(255, 0, 255), width=2)
                    d.line([px - 5, py + 5, px + 5, py - 5], fill=(255, 0, 255), width=2)
        return img

    def _save_frame(self, cam_img: Image.Image, dets: list[dict], nadir: bool, force: bool = False) -> None:
        if not force and self.step_i % self.cfg.frame_every != 0:
            return
        S = self.cfg.imgsz
        frame = Image.new("RGB", (S + S // 2, S), (16, 18, 24))
        cam = cam_img.copy()
        d = ImageDraw.Draw(cam)
        for det in dets:
            if det["cls"] in ("building",):
                continue
            col = CLASS_COLORS.get(det["cls"], (255, 255, 0))
            x1, y1, x2, y2 = det["bbox"]
            d.rectangle([x1, y1, x2, y2], outline=col, width=2 if det["cls"] in ("bird", "drone", "safe_landing") else 1)
            if det["cls"] in ("bird", "drone", "person", "safe_landing"):
                d.text((x1, max(0, y1 - 11)), det["cls"], fill=col)
        frame.paste(cam, (0, 0))
        frame.paste(self._minimap(S // 2), (S, 0))
        hud = ImageDraw.Draw(frame)
        y0 = S // 2 + 10
        lines = [
            f"t = {self.t:6.1f} s     phase: {self.phase}",
            f"alt {self.pos[2]:5.1f} m   cam: {'DOWN' if nadir else 'FORWARD'}",
            f"replans: {self.replans}   collisions: {self.collisions}",
            f"package: {'ON BOARD' if self.package else 'DELIVERED'}",
            "",
            "seen this frame:",
        ]
        counts: dict[str, int] = {}
        for det in dets:
            counts[det["cls"]] = counts.get(det["cls"], 0) + 1
        for c in ("bird", "drone", "person", "vehicle", "power_line", "safe_landing"):
            if counts.get(c):
                lines.append(f"  {c:13s} {counts[c]}")
        for i, ln in enumerate(lines):
            hud.text((S + 12, y0 + i * 16), ln, fill=(220, 225, 235))
        path = self.out / "frames" / f"f_{len(self.frame_paths):05d}.jpg"
        frame.save(path, quality=85)
        self.frame_paths.append(path)

    # ------------------------------------------------------------------
    def _finish(self, t_wall: float, success: bool, reason: str = "") -> dict:
        self.phase = "done"
        dist = 0.0
        for a, b in zip(self.traj, self.traj[1:]):
            dist += math.dist(a[:3], b[:3])
        summary = {
            "success": success,
            "reason": reason,
            "flight_time_s": round(self.t, 1),
            "distance_m": round(dist, 1),
            "replans": self.replans,
            "collisions": self.collisions,
            "min_separation_m": {k: (round(v, 2) if v < 1e8 else None) for k, v in self.min_sep.items()},
            "detections": {k: v for k, v in self.detections_count.items() if v},
            "perception": self.cfg.perception,
            "sim_wall_time_s": round(time.time() - t_wall, 1),
            "world": {"size_m": self.world.size, "seed": self.cfg.seed,
                      "buildings": len(self.world.buildings()),
                      "no_fly_zones": len(self.world.no_fly)},
        }
        self.log("mission_end", **{k: v for k, v in summary.items() if k in ("success", "reason")})
        (self.out / "mission_log.json").write_text(json.dumps({
            "summary": summary,
            "config": asdict(self.cfg),
            "events": [asdict(e) for e in self.events],
        }, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        self._draw_map(720, with_paths=True).save(self.out / "map.png")
        if self.cfg.gif and self.frame_paths:
            frames = [Image.open(p).resize((480, 320)) for p in self.frame_paths]
            frames[0].save(self.out / "mission.gif", save_all=True, append_images=frames[1:],
                           duration=int(self.cfg.dt * self.cfg.frame_every * 1000 / 2), loop=0)
        return summary
