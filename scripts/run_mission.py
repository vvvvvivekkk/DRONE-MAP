"""
Run a full delivery mission in simulation.

Oracle perception (no model needed — tests the map/planner/replanning stack):
    python scripts/run_mission.py --out runs/missions/m1

With your trained model (the real perception path):
    python scripts/run_mission.py --out runs/missions/m1_yolo \\
        --perception yolo --weights runs/skymap/skymap_v1/weights/best.pt

Outputs: mission_log.json, map.png, frames/, mission.gif
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from skymap.mission import MissionConfig, MissionSim  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="SkyMap delivery mission simulator")
    p.add_argument("--out", type=Path, default=Path("runs/missions/latest"))
    p.add_argument("--config", type=Path, default=Path("config/scene_config.yaml"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--world-size", type=float, default=300.0)
    p.add_argument("--cruise-alt", type=float, default=35.0)
    p.add_argument("--speed", type=float, default=10.0)
    p.add_argument("--perception", choices=["oracle", "yolo"], default="oracle")
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--encounters", type=int, default=3, help="Birds/drones steered across the route.")
    p.add_argument("--frame-every", type=int, default=2)
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--no-replan", action="store_true", help="Baseline: never re-plan around hazards")
    p.add_argument("--no-tracking", action="store_true", help="YOLO mode: treat each frame on its own")
    args = p.parse_args()

    scene = yaml.safe_load(open(args.config))
    # Taller skyline for the mission map so 3D routing actually matters.
    scene.setdefault("buildings", {})
    scene["buildings"]["height_m_max"] = max(scene["buildings"].get("height_m_max", 18), 36)
    # Busy sky: enough birds and other drones that the airspace is a real problem.
    ag = scene.setdefault("agents", {})
    ag["birds_min"], ag["birds_max"] = max(ag.get("birds_min", 0), 10), max(ag.get("birds_max", 0), 25)
    ag["drones_min"], ag["drones_max"] = max(ag.get("drones_min", 0), 4), max(ag.get("drones_max", 0), 8)

    cfg = MissionConfig(world_size=args.world_size, seed=args.seed, cruise_alt_m=args.cruise_alt,
                        speed_mps=args.speed, perception=args.perception, weights=args.weights,
                        conf=args.conf, encounters=args.encounters, frame_every=args.frame_every,
                        gif=not args.no_gif, replan=not args.no_replan, tracking=not args.no_tracking)
    sim = MissionSim(cfg, scene, args.out)
    print(f"[mission] city {args.world_size:.0f} m, seed {args.seed}, perception={args.perception}")
    summary = sim.run()
    print(json.dumps(summary, indent=2))
    print(f"[mission] outputs in {args.out}  (map.png, mission.gif, mission_log.json)")


if __name__ == "__main__":
    main()
