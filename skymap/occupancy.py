"""
3D occupancy map — the "map" layer of SkyMap.

A boolean voxel grid over the world: True = blocked. Built from the static
world (buildings, trees, power-line corridors, rooftop clutter) plus no-fly
zones (blocked at every altitude). Dynamic obstacles seen live by the
camera are stamped into a separate, decaying layer.

Grid indices: (ix, iy, iz) with world x = x0 + ix*res, etc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .world import Box, Prism, World

try:
    from scipy.ndimage import binary_dilation, generate_binary_structure
except ImportError:          # pragma: no cover
    binary_dilation = None


@dataclass
class OccupancyMap:
    res: float
    x0: float
    y0: float
    z0: float
    static: np.ndarray                 # (nx, ny, nz) bool — the map
    inflated: np.ndarray               # static + safety margin
    dynamic: np.ndarray                # live obstacles (with inflation), bool
    dyn_ttl: np.ndarray                # seconds remaining per dynamic voxel
    margin_m: float
    ceiling_m: float
    floor_m: float
    no_fly: list = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.static.shape  # type: ignore

    def to_index(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        return (int(math.floor((x - self.x0) / self.res)),
                int(math.floor((y - self.y0) / self.res)),
                int(math.floor((z - self.z0) / self.res)))

    def to_world(self, ix: int, iy: int, iz: int) -> tuple[float, float, float]:
        return (self.x0 + (ix + 0.5) * self.res,
                self.y0 + (iy + 0.5) * self.res,
                self.z0 + (iz + 0.5) * self.res)

    def in_bounds(self, ix: int, iy: int, iz: int) -> bool:
        nx, ny, nz = self.shape
        return 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz

    def blocked(self, ix: int, iy: int, iz: int) -> bool:
        if not self.in_bounds(ix, iy, iz):
            return True
        return bool(self.inflated[ix, iy, iz] or self.dynamic[ix, iy, iz])

    def blocked_world(self, x: float, y: float, z: float) -> bool:
        return self.blocked(*self.to_index(x, y, z))

    # ------------------------------------------------------------------
    def stamp_dynamic(self, x: float, y: float, z: float, radius_m: float, ttl_s: float = 4.0) -> int:
        """Mark a live obstacle (sphere) in the dynamic layer. Returns voxels set."""
        r = int(math.ceil(radius_m / self.res))
        cx, cy, cz = self.to_index(x, y, z)
        nx, ny, nz = self.shape
        xs = slice(max(0, cx - r), min(nx, cx + r + 1))
        ys = slice(max(0, cy - r), min(ny, cy + r + 1))
        zs = slice(max(0, cz - r), min(nz, cz + r + 1))
        if xs.start >= xs.stop or ys.start >= ys.stop or zs.start >= zs.stop:
            return 0
        gx, gy, gz = np.mgrid[xs, ys, zs]
        m = ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= r * r
        self.dynamic[xs, ys, zs] |= m
        sub = self.dyn_ttl[xs, ys, zs]
        sub[m] = np.maximum(sub[m], ttl_s)
        self.dyn_ttl[xs, ys, zs] = sub
        return int(m.sum())

    def decay(self, dt: float) -> None:
        """Age the dynamic layer; voxels expire when their TTL runs out."""
        if not self.dynamic.any():
            return
        self.dyn_ttl -= dt
        expired = self.dyn_ttl <= 0
        self.dynamic[expired] = False
        self.dyn_ttl[expired] = 0.0

    def clear_dynamic(self) -> None:
        self.dynamic[:] = False
        self.dyn_ttl[:] = 0.0

    def segment_free(self, a, b, step_frac: float = 0.5) -> bool:
        """Line-of-sight check between two world points through the grid."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        n = max(2, int(L / (self.res * step_frac)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            p = a + t * (b - a)
            if self.blocked_world(*p):
                return False
        return True


# --------------------------------------------------------------------------
def _fill_box(grid, om_params, x1, y1, z1, x2, y2, z2):
    res, x0, y0, z0 = om_params
    nx, ny, nz = grid.shape
    i1, i2 = max(0, int((x1 - x0) // res)), min(nx, int(math.ceil((x2 - x0) / res)))
    j1, j2 = max(0, int((y1 - y0) // res)), min(ny, int(math.ceil((y2 - y0) / res)))
    k1, k2 = max(0, int((z1 - z0) // res)), min(nz, int(math.ceil((z2 - z0) / res)))
    if i1 < i2 and j1 < j2 and k1 < k2:
        grid[i1:i2, j1:j2, k1:k2] = True


def build_occupancy(
    world: World,
    res: float = 2.0,
    ceiling_m: float = 90.0,
    floor_m: float = 0.0,
    margin_m: float = 3.0,
    include_classes: Iterable[str] = ("building", "tree", "power_line", "rooftop_clutter"),
) -> OccupancyMap:
    """Rasterise the static world into a voxel grid and inflate it."""
    half = world.size / 2
    x0 = y0 = -half
    z0 = floor_m
    nx = ny = int(math.ceil(world.size / res))
    nz = int(math.ceil((ceiling_m - floor_m) / res))
    grid = np.zeros((nx, ny, nz), dtype=bool)
    params = (res, x0, y0, z0)
    include = set(include_classes)

    for o in world.objects:
        if o.cls not in include:
            continue
        if o.cls == "power_line":
            a, b, h = o.meta["a"], o.meta["b"], o.meta["h"]
            # Wire corridor: a slab from (h - 2.5) to (h + 0.5) along the span.
            n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (res * 0.5)))
            for t in np.linspace(0, 1, n):
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                _fill_box(grid, params, x - 0.8, y - 0.8, h - 2.5, x + 0.8, y + 0.8, h + 0.5)
            _fill_box(grid, params, a[0] - 0.3, a[1] - 0.3, 0, a[0] + 0.3, a[1] + 0.3, h + 0.5)
            continue
        for p in o.parts:
            if isinstance(p, Box):
                # Axis-aligned bound of the (possibly yawed) box.
                c, s = abs(math.cos(p.yaw)), abs(math.sin(p.yaw))
                hw = (p.w * c + p.d * s) / 2
                hd = (p.w * s + p.d * c) / 2
                _fill_box(grid, params, p.cx - hw, p.cy - hd, p.z0, p.cx + hw, p.cy + hd, p.z0 + p.h)
            elif isinstance(p, Prism):
                r = max(p.r_bot, p.r_top)
                _fill_box(grid, params, p.cx - r, p.cy - r, p.z0, p.cx + r, p.cy + r, p.z0 + p.h)

    # No-fly zones: blocked columns at every altitude.
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * res, y0 + (np.arange(ny) + 0.5) * res, indexing="ij")
    for nfz in world.no_fly:
        col = (gx - nfz.cx) ** 2 + (gy - nfz.cy) ** 2 <= nfz.r ** 2
        grid[col, :] = True

    # Safety inflation.
    r = int(math.ceil(margin_m / res))
    if r > 0 and binary_dilation is not None:
        struct = generate_binary_structure(3, 1)
        inflated = binary_dilation(grid, structure=struct, iterations=r)
    else:
        inflated = grid.copy()
    # The ground itself: keep the lowest layer blocked (no flying through dirt).
    inflated[:, :, 0] = True

    return OccupancyMap(res, x0, y0, z0, grid, inflated,
                        np.zeros_like(grid), np.zeros(grid.shape, dtype=np.float32),
                        margin_m, ceiling_m, floor_m, list(world.no_fly))
