"""
Pinhole camera.

Pose: position (x, y, z) in world metres, yaw (heading, radians, 0 = +x/east,
counter-clockwise), pitch (radians, 0 = horizon, -pi/2 = straight down).

Camera frame: x_c right, y_c up, z_c forward (depth). Image: u right, v down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    width: int = 640
    height: int = 640
    hfov_deg: float = 70.0
    near: float = 0.3

    def __post_init__(self) -> None:
        self._update()

    # ------------------------------------------------------------------
    def _update(self) -> None:
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        f = np.array([cp * cy, cp * sy, sp])
        r = np.array([sy, -cy, 0.0])           # horizontal right-of-heading (works at nadir too)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])           # world -> camera rotation (rows)
        self.C = np.array([self.x, self.y, self.z])
        self.fx = (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)
        self.fy = self.fx
        self.cx = self.width / 2
        self.cy = self.height / 2
        self.forward = f

    def set_pose(self, x=None, y=None, z=None, yaw=None, pitch=None) -> None:
        if x is not None: self.x = x
        if y is not None: self.y = y
        if z is not None: self.z = z
        if yaw is not None: self.yaw = yaw
        if pitch is not None: self.pitch = pitch
        self._update()

    @property
    def vfov(self) -> float:
        return 2 * math.atan((self.height / 2) / self.fy)

    # ------------------------------------------------------------------
    def to_cam(self, pts: np.ndarray) -> np.ndarray:
        """(N,3) world -> (N,3) camera coords."""
        return (pts - self.C) @ self.R.T

    def project_cam(self, pc: np.ndarray) -> np.ndarray:
        """(N,3) camera coords with z>0 -> (N,2) pixel coords."""
        z = pc[:, 2:3]
        u = self.cx + self.fx * pc[:, 0:1] / z
        v = self.cy - self.fy * pc[:, 1:2] / z
        return np.hstack([u, v])

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit ray in world frame through pixel (u, v)."""
        d_cam = np.array([(u - self.cx) / self.fx, -(v - self.cy) / self.fy, 1.0])
        d = self.R.T @ d_cam
        return d / np.linalg.norm(d)

    def sphere_visible(self, center, radius: float, max_dist: float = 1e9) -> bool:
        """Cheap frustum test for a bounding sphere."""
        pc = (np.asarray(center) - self.C) @ self.R.T
        z = pc[2]
        if z < -radius or z - radius > max_dist:
            return False
        if z <= self.near:
            return True   # straddles / near camera — let clipping decide
        tx = (self.width / 2) / self.fx
        ty = (self.height / 2) / self.fy
        # Distance to side planes, scaled.
        if abs(pc[0]) - tx * z > radius * math.sqrt(1 + tx * tx):
            return False
        if abs(pc[1]) - ty * z > radius * math.sqrt(1 + ty * ty):
            return False
        return True


# --------------------------------------------------------------------------
# Near-plane clipping (Sutherland-Hodgman, single plane z_c >= near)
# --------------------------------------------------------------------------
def clip_polygon_near(pc: np.ndarray, near: float) -> np.ndarray:
    """Clip a camera-space polygon (N,3) against z >= near."""
    out = []
    n = len(pc)
    for i in range(n):
        a, b = pc[i], pc[(i + 1) % n]
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out) if out else np.zeros((0, 3))


def clip_segment_near(a: np.ndarray, b: np.ndarray, near: float):
    ina, inb = a[2] >= near, b[2] >= near
    if ina and inb:
        return a, b
    if not ina and not inb:
        return None
    t = (near - a[2]) / (b[2] - a[2])
    p = a + t * (b - a)
    return (a, p) if ina else (p, b)
