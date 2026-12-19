"""
World-space tracking of airborne hazards (birds, other drones).

A detector alone sees each frame on its own: it knows where a bird is, not
where it is going. This tracker links detections across frames, so every
tracked bird/drone gets an id and a velocity estimate. The planner then
blocks the space the bird is *about to* fly through, not just where it was.

How it works (simple and fast, runs every frame):
  1. Predict each existing track forward: pos + vel * dt.
  2. Match new detections to predicted tracks of the same class by distance
     (greedy, closest first), within a gate that grows with range because
     monocular range estimates are noisy far away.
  3. Matched track: smooth position and velocity (exponential moving average).
     Unmatched detection: start a new track (velocity unknown until a 2nd hit).
  4. Tracks not seen for max_age_s are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

AIRBORNE = ("bird", "drone")


@dataclass
class Track:
    tid: int
    cls: str
    pos: np.ndarray
    vel: Optional[np.ndarray] = None
    t_last: float = 0.0
    hits: int = 1
    history: list = field(default_factory=list)


class HazardTracker:
    def __init__(self, gate_m: float = 6.0, gate_per_100m: float = 10.0, max_age_s: float = 1.5,
                 alpha_pos: float = 0.6, alpha_vel: float = 0.4, max_speed: float = 25.0,
                 min_hits_for_vel: int = 2):
        self.gate_m, self.gate_per_100m = gate_m, gate_per_100m
        self.max_age_s, self.max_speed = max_age_s, max_speed
        self.a_pos, self.a_vel = alpha_pos, alpha_vel
        self.min_hits = min_hits_for_vel
        self.tracks: list[Track] = []
        self._next = 1

    def _gate(self, rng_m: float) -> float:
        return self.gate_m + self.gate_per_100m * rng_m / 100.0

    def update(self, dets: list[dict], t: float, cam_pos: Optional[np.ndarray] = None) -> list[dict]:
        """dets: [{cls, pos(xyz)}...]. Adds 'tid' and 'vel' (None until known) to airborne dets."""
        self.tracks = [tr for tr in self.tracks if t - tr.t_last <= self.max_age_s]
        air = [d for d in dets if d["cls"] in AIRBORNE and d.get("pos") is not None]
        pairs = []
        for i, d in enumerate(air):
            p = np.asarray(d["pos"], float)
            rng_m = float(np.linalg.norm(p - cam_pos)) if cam_pos is not None else 30.0
            g = self._gate(rng_m)
            for j, tr in enumerate(self.tracks):
                if tr.cls != d["cls"]:
                    continue
                pred = tr.pos + (tr.vel if tr.vel is not None else 0) * (t - tr.t_last)
                dist = float(np.linalg.norm(p - pred))
                if dist < g:
                    pairs.append((dist, i, j))
        used_d, used_t = set(), set()
        for dist, i, j in sorted(pairs):
            if i in used_d or j in used_t:
                continue
            used_d.add(i); used_t.add(j)
            tr, d = self.tracks[j], air[i]
            p = np.asarray(d["pos"], float)
            dt = max(t - tr.t_last, 1e-3)
            pred = tr.pos + (tr.vel if tr.vel is not None else 0) * dt
            new_pos = self.a_pos * p + (1 - self.a_pos) * pred
            v_obs = (new_pos - tr.pos) / dt
            sp = float(np.linalg.norm(v_obs))
            if sp > self.max_speed:
                v_obs *= self.max_speed / sp
            tr.vel = v_obs if tr.vel is None else self.a_vel * v_obs + (1 - self.a_vel) * tr.vel
            tr.pos, tr.t_last = new_pos, t
            tr.hits += 1
            tr.history.append((t, *new_pos.tolist()))
            d["tid"] = tr.tid
            d["vel"] = tuple(tr.vel.tolist()) if tr.hits >= self.min_hits else None
            d["pos"] = new_pos
        for i, d in enumerate(air):
            if i in used_d:
                continue
            p = np.asarray(d["pos"], float)
            tr = Track(self._next, d["cls"], p, None, t, 1, [(t, *p.tolist())])
            self._next += 1
            self.tracks.append(tr)
            d["tid"], d["vel"] = tr.tid, None
        return dets

    @property
    def n_tracks(self) -> int:
        return len(self.tracks)
