"""
Painter's-algorithm renderer with an object-ID buffer.

Why an ID buffer: we render every face twice — once shaded into the RGB
image, once as a flat integer object id into a parallel buffer. The visible
pixels of each object in the ID buffer give an *occlusion-aware* bounding
box: a person hidden behind a wall gets no label, a bird half-hidden by a
tree gets a box around the visible half. That is exactly what a real
annotator would draw.

ID buffer values: 0 = sky, 1 = unlabeled solid (ground, roads, poles...),
>= 2 = WorldObject.oid.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .camera import Camera, clip_polygon_near, clip_segment_near
from .classes import CLASS_ID, CLASSES, MIN_PIXELS
from .world import Box, Flat, Line, Prism, World, WorldObject

try:
    from scipy.ndimage import find_objects as _find_objects
except ImportError:          # pragma: no cover
    _find_objects = None

try:
    import cv2
except ImportError:          # pragma: no cover
    cv2 = None

SKY_ID, SOLID_ID = 0, 1


@dataclass
class Face:
    pts: np.ndarray          # (k,3) world
    color: tuple[float, float, float]
    normal: Optional[np.ndarray]
    draw_id: int
    key: float = 0.0         # painter depth key


@dataclass
class RenderResult:
    image: Image.Image
    ids: np.ndarray                                   # (H,W) int32
    labels: list[tuple[int, float, float, float, float]]   # YOLO rows
    visible: dict[int, tuple[str, tuple[int, int, int, int], int]] = field(default_factory=dict)
    zones: list[tuple[int, tuple[int, int, int, int]]] = field(default_factory=list)  # (zone index, bbox)


# --------------------------------------------------------------------------
# Primitive -> faces
# --------------------------------------------------------------------------
_UP = np.array([0.0, 0.0, 1.0])
_DOWN = -_UP


def _box_faces(b: Box, draw_id: int) -> list[Face]:
    ex = np.array([math.cos(b.yaw), math.sin(b.yaw), 0.0])
    ey = np.array([-math.sin(b.yaw), math.cos(b.yaw), 0.0])
    c = np.array([b.cx, b.cy, b.z0])
    hx, hy = ex * b.w / 2, ey * b.d / 2
    z0, z1 = np.zeros(3), np.array([0.0, 0.0, b.h])
    p = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz, zz in ((0, z0), (1, z1)):
                p[(sx, sy, sz)] = c + sx * hx + sy * hy + zz
    col = b.color
    return [
        Face(np.array([p[(1, -1, 0)], p[(1, 1, 0)], p[(1, 1, 1)], p[(1, -1, 1)]]), col, ex, draw_id),
        Face(np.array([p[(-1, 1, 0)], p[(-1, -1, 0)], p[(-1, -1, 1)], p[(-1, 1, 1)]]), col, -ex, draw_id),
        Face(np.array([p[(1, 1, 0)], p[(-1, 1, 0)], p[(-1, 1, 1)], p[(1, 1, 1)]]), col, ey, draw_id),
        Face(np.array([p[(-1, -1, 0)], p[(1, -1, 0)], p[(1, -1, 1)], p[(-1, -1, 1)]]), col, -ey, draw_id),
        Face(np.array([p[(-1, -1, 1)], p[(1, -1, 1)], p[(1, 1, 1)], p[(-1, 1, 1)]]), col, _UP, draw_id),
        Face(np.array([p[(-1, 1, 0)], p[(1, 1, 0)], p[(1, -1, 0)], p[(-1, -1, 0)]]), col, _DOWN, draw_id),
    ]


def _prism_faces(pr: Prism, draw_id: int) -> list[Face]:
    n = pr.n
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cs, sn = np.cos(ang), np.sin(ang)
    bot = np.stack([pr.cx + pr.r_bot * cs, pr.cy + pr.r_bot * sn, np.full(n, pr.z0)], 1)
    top = np.stack([pr.cx + pr.r_top * cs, pr.cy + pr.r_top * sn, np.full(n, pr.z0 + pr.h)], 1)
    faces = []
    slope = (pr.r_bot - pr.r_top) / max(pr.h, 1e-6)
    for i in range(n):
        j = (i + 1) % n
        mid = (ang[i] + ang[j]) / 2 if j else (ang[i] + 2 * np.pi) / 2
        nrm = np.array([math.cos(mid), math.sin(mid), slope])
        nrm /= np.linalg.norm(nrm)
        faces.append(Face(np.array([bot[i], bot[j], top[j], top[i]]), pr.color, nrm, draw_id))
    faces.append(Face(top.copy(), pr.color, _UP, draw_id))
    faces.append(Face(bot[::-1].copy(), pr.color, _DOWN, draw_id))
    return faces


def _flat_face(f: Flat, draw_id: int) -> Face:
    pts = np.array([[x, y, f.z] for x, y in f.pts])
    return Face(pts, f.color, _UP, draw_id)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _convex_hull(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _shade(color, normal, sun, strength, fog_f, fog_rgb) -> tuple[int, int, int]:
    if normal is None:
        lam = 1.0
    else:
        lam = 0.55 + 0.45 * max(0.0, float(normal @ sun))
    lam *= strength
    out = []
    for c, fc in zip(color, fog_rgb):
        v = c * lam * (1 - fog_f) + fc * fog_f
        out.append(int(max(0, min(255, v * 255))))
    return tuple(out)  # type: ignore


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Renderer:
    def __init__(self, max_dist: float = 650.0, blur: bool = True, noise: float = 3.0,
                 label_max_dist: float = 220.0):
        self.max_dist = max_dist
        self.blur = blur
        self.noise = noise
        self.label_max_dist = label_max_dist

    # ------------------------------------------------------------------
    def render(
        self,
        world: World,
        cam: Camera,
        rng: Optional[random.Random] = None,
        label_safe_zones: Optional[bool] = None,
        hide_oids: Optional[set[int]] = None,
    ) -> RenderResult:
        rng = rng or random.Random(0)
        W, H = cam.width, cam.height
        L = world.lighting
        sun = np.asarray(L["sun_dir"], dtype=float)
        strength = L.get("strength", 1.0)
        haze = L.get("haze", 0.1)
        fog_rgb = (0.78, 0.8, 0.84)
        fog_k = 0.0006 + haze * 0.006
        hide_oids = hide_oids or set()
        if label_safe_zones is None:
            label_safe_zones = cam.pitch <= math.radians(-45)

        # ---- Sky gradient ------------------------------------------------
        top = np.array([0.42, 0.62, 0.86]) * (1 - haze) + np.array(fog_rgb) * haze
        bot = np.array(fog_rgb)
        t = np.linspace(0, 1, H)[:, None]
        sky = ((top * (1 - t) + bot * t) * 255).astype(np.uint8)
        img = Image.fromarray(np.repeat(sky[:, None, :], W, axis=1), "RGB")
        idimg = Image.new("I", (W, H), SKY_ID)
        draw = ImageDraw.Draw(img, "RGBA")
        idraw = ImageDraw.Draw(idimg)
        C = cam.C

        def dist(p):
            return float(np.linalg.norm(p - C))

        def draw_poly(pts_world, rgb, did):
            pc = cam.to_cam(pts_world)
            if (pc[:, 2] < cam.near).any():
                pc = clip_polygon_near(pc, cam.near)
                if len(pc) < 3:
                    return
            uv = cam.project_cam(pc)
            if (uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H):
                return
            poly = [(float(a), float(b)) for a, b in uv]
            draw.polygon(poly, fill=rgb)
            idraw.polygon(poly, fill=did)

        # ---- Ground tiles (texture + distance fog) ----------------------
        gcol = np.asarray(L.get("ground_rgb", (0.42, 0.36, 0.3)))
        half = world.size / 2
        tile_rng = random.Random(world.seed * 7919 + 1)
        tiles = []
        for size, extent in ((8.0, half + 8), (48.0, self.max_dist)):
            n = int(math.ceil(extent / size))
            for i in range(-n, n):
                for j in range(-n, n):
                    x0, y0 = i * size, j * size
                    if size > 8 and -half - 8 <= x0 < half + 8 and -half - 8 <= y0 < half + 8:
                        continue
                    jit = tile_rng.uniform(-0.035, 0.035)
                    tiles.append((x0, y0, size, jit))
        for x0, y0, s, jit in tiles:
            ctr = np.array([x0 + s / 2, y0 + s / 2, 0.0])
            if not cam.sphere_visible(ctr, s * 0.72, self.max_dist):
                continue
            d = dist(ctr)
            ff = 1 - math.exp(-d * fog_k)
            c = tuple(min(1.0, max(0.0, g + jit)) for g in gcol)
            pts = np.array([[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0]], float)
            draw_poly(pts, _shade(c, _UP, sun, strength, ff, fog_rgb), SOLID_ID)

        # ---- Collect faces ------------------------------------------------
        visible_objs: list[WorldObject] = []
        for o in world.objects:
            if o.oid in hide_oids:
                continue
            if cam.sphere_visible(o.center, o.radius, self.max_dist):
                visible_objs.append(o)

        flats: list[Face] = []
        faces: list[Face] = []
        lines: list[tuple[Line, int, float]] = []
        for o in visible_objs:
            did = o.oid if o.cls is not None else SOLID_ID
            for p in o.parts:
                if isinstance(p, Flat):
                    flats.append(_flat_face(p, did))
                elif isinstance(p, Box):
                    faces.extend(_box_faces(p, did))
                elif isinstance(p, Prism):
                    faces.extend(_prism_faces(p, did))
                elif isinstance(p, Line):
                    lines.append((p, did, dist(np.asarray(o.center))))

        # Flats: coplanar ground overlays, draw low-to-high.
        flats.sort(key=lambda f: f.pts[0, 2])
        for f in flats:
            ctr = f.pts.mean(0)
            ff = 1 - math.exp(-dist(ctr) * fog_k)
            draw_poly(f.pts, _shade(f.color, f.normal, sun, strength, ff, fog_rgb), f.draw_id)

        # ---- Shadows (buildings + trees) on the ground ------------------
        if sun[2] > 0.05:
            sh = sun / sun[2]
            for o in visible_objs:
                if o.cls not in ("building", "tree", "vehicle"):
                    continue
                pts2 = []
                for p in o.parts:
                    if isinstance(p, Box):
                        for f in _box_faces(p, 0)[4:5]:      # top face corners
                            for q in f.pts:
                                pts2.append((q[0] - sh[0] * q[2], q[1] - sh[1] * q[2]))
                                pts2.append((q[0], q[1]))
                    elif isinstance(p, Prism) and p.r_top > 0.3:
                        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
                        ztop = p.z0 + p.h
                        for a in ang:
                            x = p.cx + p.r_top * math.cos(a)
                            y = p.cy + p.r_top * math.sin(a)
                            pts2.append((x - sh[0] * ztop, y - sh[1] * ztop))
                            pts2.append((p.cx + p.r_bot * math.cos(a) - sh[0] * p.z0,
                                         p.cy + p.r_bot * math.sin(a) - sh[1] * p.z0))
                hull = _convex_hull(pts2)
                if len(hull) < 3:
                    continue
                pw = np.array([[x, y, 0.045] for x, y in hull])
                pc = cam.to_cam(pw)
                if (pc[:, 2] < cam.near).any():
                    pc = clip_polygon_near(pc, cam.near)
                    if len(pc) < 3:
                        continue
                uv = cam.project_cam(pc)
                draw.polygon([(float(a), float(b)) for a, b in uv], fill=(0, 0, 0, 85))

        # ---- 3D faces: back-face cull, painter sort ---------------------
        # Key = distance to the face's FARTHEST vertex. In a city of boxes standing
        # on surfaces this beats centroid sorting: a roof (far edge) is drawn
        # before the tank standing on it, and a tree behind a building (farther
        # still) is drawn before the roof that hides it.
        drawable = []
        for f in faces:
            ctr = f.pts.mean(0)
            if f.normal is not None and float(f.normal @ (C - ctr)) <= 0:
                continue
            d = np.linalg.norm(f.pts - C, axis=1)
            f.key = float(d.max()) + (0.05 if f.normal is not None and f.normal[2] > 0.99 else 0.0)
            drawable.append(f)
        drawable.sort(key=lambda f: -f.key)
        for f in drawable:
            ff = 1 - math.exp(-f.key * fog_k)
            draw_poly(f.pts, _shade(f.color, f.normal, sun, strength, ff, fog_rgb), f.draw_id)

        # ---- Lines (power-line wires) — drawn last, thin -----------------
        for ln, did, dd in sorted(lines, key=lambda t: -t[2]):
            pc_all = cam.to_cam(np.asarray(ln.pts, float))
            ff = 1 - math.exp(-dd * fog_k)
            rgb = _shade(ln.color, None, sun, strength, ff, fog_rgb)
            for a, b in zip(pc_all[:-1], pc_all[1:]):
                seg = clip_segment_near(a, b, cam.near)
                if seg is None:
                    continue
                uv = cam.project_cam(np.stack(seg))
                xy = [(float(uv[0, 0]), float(uv[0, 1])), (float(uv[1, 0]), float(uv[1, 1]))]
                draw.line(xy, fill=rgb, width=ln.width)
                idraw.line(xy, fill=did, width=max(1, ln.width))

        # ---- Labels from the ID buffer ----------------------------------
        ids = np.asarray(idimg, dtype=np.int32)
        labels, visible = self._labels_from_ids(world, ids, visible_objs, C, self.label_max_dist)

        zones_out = []
        if label_safe_zones:
            for zi, z in enumerate(world.safe_zones):
                bb = self._zone_bbox(cam, z, ids)
                if bb is None:
                    continue
                x1, y1, x2, y2 = bb
                labels.append((CLASS_ID["safe_landing"], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                               (x2 - x1) / W, (y2 - y1) / H))
                zones_out.append((zi, bb))

        # ---- Camera realism: slight blur + sensor noise ----------------
        arr = np.asarray(img).copy()
        if cv2 is not None:
            if self.blur:
                arr = cv2.GaussianBlur(arr, (3, 3), 0.6)
            if self.noise > 0:
                noise = np.empty_like(arr)
                cv2.randn(noise, 0, self.noise)
                arr = cv2.add(arr, noise)
        return RenderResult(Image.fromarray(arr), ids, labels, visible, zones_out)

    # ------------------------------------------------------------------
    @staticmethod
    def _labels_from_ids(world: World, ids: np.ndarray, objs: list[WorldObject],
                         cam_c: np.ndarray, label_max_dist: float):
        H, W = ids.shape
        labels: list[tuple[int, float, float, float, float]] = []
        visible: dict[int, tuple[str, tuple[int, int, int, int], int]] = {}
        # Very distant small objects are a few noisy pixels — don't ask the model
        # to find them. Buildings are big enough to keep at any range.
        labeled = {
            o.oid: o for o in objs
            if o.cls is not None and o.cls != "safe_landing"
            and (o.cls == "building" or np.linalg.norm(np.asarray(o.center) - cam_c) < label_max_dist)
        }
        if not labeled:
            return labels, visible
        counts = np.bincount(ids.ravel())
        if _find_objects is not None:
            slices = _find_objects(ids)
        else:
            slices = None
        for oid, o in labeled.items():
            if oid >= len(counts) or counts[oid] < MIN_PIXELS.get(o.cls, 6):
                continue
            if slices is not None:
                sl = slices[oid - 1]
                if sl is None:
                    continue
                y1, y2 = sl[0].start, sl[0].stop
                x1, x2 = sl[1].start, sl[1].stop
            else:
                ys, xs = np.nonzero(ids == oid)
                y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            visible[oid] = (o.cls, (int(x1), int(y1), int(x2), int(y2)), int(counts[oid]))
            labels.append((CLASS_ID[o.cls], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
        return labels, visible

    @staticmethod
    def _zone_bbox(cam: Camera, z, ids: np.ndarray):
        H, W = ids.shape
        # Square inscribed in the clearance circle, so no corner touches an obstacle.
        a = z.r / math.sqrt(2)
        corners = np.array([[z.cx - a, z.cy - a, z.z + 0.03], [z.cx + a, z.cy - a, z.z + 0.03],
                            [z.cx + a, z.cy + a, z.z + 0.03], [z.cx - a, z.cy + a, z.z + 0.03]])
        pc = cam.to_cam(corners)
        if (pc[:, 2] < cam.near).any():
            return None
        uv = cam.project_cam(pc)
        x1, y1 = uv.min(0)
        x2, y2 = uv.max(0)
        full_area = max(1.0, (x2 - x1) * (y2 - y1))
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            return None
        if (cx2 - cx1) * (cy2 - cy1) < 0.6 * full_area:
            return None          # mostly out of frame
        # Rasterise the zone polygon and check it is really the expected surface.
        ix1, iy1, ix2, iy2 = int(cx1), int(cy1), int(math.ceil(cx2)), int(math.ceil(cy2))
        mask = Image.new("L", (ix2 - ix1, iy2 - iy1), 0)
        ImageDraw.Draw(mask).polygon([(float(a - ix1), float(b - iy1)) for a, b in uv], fill=1)
        m = np.asarray(mask, dtype=bool)
        if m.sum() < MIN_PIXELS["safe_landing"]:
            return None
        patch = ids[iy1:iy2, ix1:ix2]
        want = z.surface_oid if z.surface_oid >= 0 else SOLID_ID
        frac = float((patch[m] == want).mean())
        if frac < 0.75:
            return None          # occluded / something standing in it
        return (int(cx1), int(cy1), int(math.ceil(cx2)), int(math.ceil(cy2)))


def draw_labels(img: Image.Image, labels, names=CLASSES) -> Image.Image:
    """Overlay YOLO rows on a copy of img (debug helper)."""
    from .classes import CLASS_COLORS
    out = img.copy()
    d = ImageDraw.Draw(out)
    W, H = out.size
    for cls, xc, yc, w, h in labels:
        name = names[cls]
        col = CLASS_COLORS.get(name, (255, 255, 0))
        x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H
        x2, y2 = (xc + w / 2) * W, (yc + h / 2) * H
        d.rectangle([x1, y1, x2, y2], outline=col, width=2 if name in ("safe_landing", "building") else 1)
        if (x2 - x1) > 18 or name in ("bird", "drone", "person"):
            d.text((x1 + 1, max(0, y1 - 10)), name, fill=col)
    return out
