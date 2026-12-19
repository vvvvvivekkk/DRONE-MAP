"""
Fly many cities and report the numbers that matter for safety.

    python scripts/eval_missions.py --weights runs/dronemap/v2_final/weights/best.pt --seeds 20
    python scripts/eval_missions.py --modes oracle yolo_track --seeds 5     # quick check

Modes:
  oracle        perfect detector (upper bound for the planner)
  yolo_track    trained model + tracker + re-planning (the full system)
  yolo_notrack  trained model, no tracker (each frame on its own)
  no_replan     trained model, never re-plans (baseline: how often would it hit something?)

Writes runs/missions/eval/<mode>.csv and summary.json. A near miss = a bird or
drone came closer than the 6 m safety bubble / 2 (3 m).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skymap.mission import MissionConfig, MissionSim  # noqa: E402

MODES = {
    "oracle": dict(perception="oracle"),
    "yolo_track": dict(perception="yolo", tracking=True, replan=True),
    "yolo_notrack": dict(perception="yolo", tracking=False, replan=True),
    "no_replan": dict(perception="yolo", tracking=True, replan=False),
}


def scene_cfg(path: Path) -> dict:
    scene = yaml.safe_load(open(path))
    scene.setdefault("buildings", {})
    scene["buildings"]["height_m_max"] = max(scene["buildings"].get("height_m_max", 18), 36)
    ag = scene.setdefault("agents", {})
    ag["birds_min"], ag["birds_max"] = max(ag.get("birds_min", 0), 10), max(ag.get("birds_max", 0), 25)
    ag["drones_min"], ag["drones_max"] = max(ag.get("drones_min", 0), 4), max(ag.get("drones_max", 0), 8)
    return scene


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None)
    p.add_argument("--modes", nargs="*", default=list(MODES))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=101)
    p.add_argument("--encounters", type=int, default=3)
    p.add_argument("--config", type=Path, default=ROOT / "config" / "scene_config.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "missions" / "eval")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in a.modes:
        opts = MODES[mode]
        if opts["perception"] == "yolo" and not a.weights:
            print(f"[missions] skip {mode}: needs --weights")
            continue
        rows, skipped, s = [], [], a.first_seed - 1
        while len(rows) < a.seeds and s < a.first_seed + a.seeds * 3:
            s += 1
            cfg = MissionConfig(seed=s, weights=a.weights, encounters=a.encounters, gif=False,
                                frame_every=10_000, **opts)
            t0 = time.time()
            res = MissionSim(cfg, scene_cfg(a.config), a.out / mode / f"seed{s}").run()
            if str(res.get("reason", "")).startswith("no free airspace"):
                skipped.append(s)          # unusable city layout (pad boxed in): not a drone failure
                print(f"[missions] {mode:12s} seed {s}: skipped ({res['reason']})", flush=True)
                continue
            ms = res.get("min_separation_m", {})
            row = {"seed": s, "success": int(bool(res["success"])), "collisions": res["collisions"],
                   "replans": res["replans"], "flight_time_s": res["flight_time_s"],
                   "distance_m": res["distance_m"], "min_sep_bird_m": ms.get("bird"),
                   "min_sep_drone_m": ms.get("drone"), "wall_s": round(time.time() - t0, 1),
                   "reason": res.get("reason", "")}
            rows.append(row)
            print(f"[missions] {mode:12s} seed {s}: ok={row['success']} coll={row['collisions']} "
                  f"bird {row['min_sep_bird_m']} m  drone {row['min_sep_drone_m']} m  replans {row['replans']}",
                  flush=True)
        with open(a.out / f"{mode}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
        seps = [min(x for x in (r["min_sep_bird_m"], r["min_sep_drone_m"]) if x is not None)
                for r in rows if r["min_sep_bird_m"] is not None or r["min_sep_drone_m"] is not None] or [float("nan")]
        summary[mode] = {
            "missions": len(rows),
            "skipped_cities": skipped,
            "success_rate": round(sum(r["success"] for r in rows) / len(rows), 3),
            "missions_with_collision": sum(1 for r in rows if r["collisions"] > 0),
            "near_misses_lt_3m": sum(1 for x in seps if x < 3.0),
            "median_min_sep_m": round(st.median(seps), 2),
            "worst_min_sep_m": round(min(seps), 2),
            "mean_replans": round(st.mean(r["replans"] for r in rows), 1),
            "mean_flight_time_s": round(st.mean(r["flight_time_s"] for r in rows), 1),
        }
        print(f"[missions] {mode}: {summary[mode]}")
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
