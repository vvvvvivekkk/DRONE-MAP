"""
3D route planner — A* over the occupancy grid ("directions" in Google Maps).

- 26-connected moves (straight, diagonal, vertical).
- Cost = distance + vertical-climb penalty (energy) + altitude-band penalty
  (prefer a cruise layer; regulations cap altitude).
- Euclidean heuristic (admissible).
- Line-of-sight smoothing turns the staircase of voxels into a few long legs.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .occupancy import OccupancyMap


@dataclass
class PlanResult:
    ok: bool
    waypoints: list[tuple[float, float, float]] = field(default_factory=list)
    raw_cells: int = 0
    expansions: int = 0
    length_m: float = 0.0
    ms: float = 0.0
    reason: str = ""


def free_above(om: OccupancyMap, x: float, y: float, z_min: float, z_max: Optional[float] = None) -> Optional[float]:
    """Lowest free altitude >= z_min above (x, y), or None."""
    z_max = z_max if z_max is not None else om.ceiling_m - om.res
    z = z_min
    while z <= z_max:
        if not om.blocked_world(x, y, z):
            return z
        z += om.res / 2
    return None


_NEIGHBORS = [(dx, dy, dz) for dx, dy, dz in itertools.product((-1, 0, 1), repeat=3) if (dx, dy, dz) != (0, 0, 0)]


def plan_path(
    om: OccupancyMap,
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    cruise_alt_m: float = 35.0,
    alt_weight: float = 0.04,
    climb_penalty: float = 1.6,
    max_expansions: int = 400_000,
    smooth: bool = True,
    heuristic_weight: float = 1.0,
) -> PlanResult:
    """heuristic_weight > 1 = weighted A*: much faster, path within that factor of optimal.
    Use ~1.5 for in-flight replans where speed matters more than the last few metres."""
    t0 = time.perf_counter()
    s = om.to_index(*start)
    g = om.to_index(*goal)
    if not om.in_bounds(*s) or not om.in_bounds(*g):
        return PlanResult(False, reason="start or goal outside map")
    if om.blocked(*g):
        return PlanResult(False, reason="goal cell blocked")

    nx, ny, nz = om.shape
    res = om.res
    pref_k = int((cruise_alt_m - om.z0) / res)
    static = om.inflated
    dyn = om.dynamic

    step_cost = {}
    for d in _NEIGHBORS:
        horiz = math.hypot(d[0], d[1])
        step_cost[d] = (math.sqrt(horiz * horiz + d[2] * d[2]) + (climb_penalty - 1.0) * abs(d[2])) * res

    gx, gy, gz = g

    hw = heuristic_weight * res

    def h(i, j, k):
        return math.sqrt((i - gx) ** 2 + (j - gy) ** 2 + (k - gz) ** 2) * hw

    def key(i, j, k):
        return (i * ny + j) * nz + k

    start_key = key(*s)
    gscore = {start_key: 0.0}
    parent: dict[int, int] = {}
    openq = [(h(*s), 0.0, s)]
    closed = set()
    expansions = 0
    found = False
    while openq:
        f, gc, (i, j, k) = heapq.heappop(openq)
        ck = key(i, j, k)
        if ck in closed:
            continue
        closed.add(ck)
        if (i, j, k) == g:
            found = True
            break
        expansions += 1
        if expansions > max_expansions:
            break
        for d in _NEIGHBORS:
            a, b, c = i + d[0], j + d[1], k + d[2]
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                continue
            if static[a, b, c] or dyn[a, b, c]:
                continue
            nk = key(a, b, c)
            if nk in closed:
                continue
            ng = gc + step_cost[d] + alt_weight * abs(c - pref_k) * res
            if ng < gscore.get(nk, math.inf):
                gscore[nk] = ng
                parent[nk] = ck
                heapq.heappush(openq, (ng + h(a, b, c), ng, (a, b, c)))

    ms = (time.perf_counter() - t0) * 1000
    if not found:
        return PlanResult(False, expansions=expansions, ms=ms,
                          reason="no path (budget exhausted)" if expansions > max_expansions else "no path")

    # Reconstruct.
    cells = []
    cur = key(*g)
    while True:
        k_ = cur % nz
        j_ = (cur // nz) % ny
        i_ = cur // (nz * ny)
        cells.append((i_, j_, k_))
        if cur == start_key:
            break
        cur = parent[cur]
    cells.reverse()
    pts = [om.to_world(*c) for c in cells]
    pts[0] = tuple(start)  # type: ignore
    pts[-1] = tuple(goal)  # type: ignore

    if smooth and len(pts) > 2:
        pts = smooth_path(om, pts)

    length = float(sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(pts, pts[1:])))
    return PlanResult(True, pts, len(cells), expansions, length, (time.perf_counter() - t0) * 1000)


def smooth_path(om: OccupancyMap, pts: list) -> list:
    """Greedy line-of-sight pruning."""
    out = [pts[0]]
    i = 0
    n = len(pts)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not om.segment_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def path_blocked(om: OccupancyMap, pts: list, from_index: int = 0, lookahead_m: float = 1e9,
                 start_point=None) -> Optional[int]:
    """Return the index of the first leg that is now blocked (dynamic layer included)."""
    travelled = 0.0
    prev = start_point if start_point is not None else pts[from_index]
    for idx in range(from_index, len(pts)):
        nxt = pts[idx]
        if not om.segment_free(prev, nxt):
            return idx
        travelled += float(np.linalg.norm(np.subtract(nxt, prev)))
        if travelled > lookahead_m:
            return None
        prev = nxt
    return None
