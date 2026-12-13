"""
SkyMap dataset generator v2 — 9 classes, multi-view, parallel.

Builds many procedural cities and renders several camera views per city:
  - nadir views   (camera looking down, 10–55 m up)   -> landing, ground hazards
  - forward views (camera looking ahead, 8–70 m up)  -> cruise hazards: birds,
                                                         drones, wires, buildings
Splits train/val BY CITY so validation scenes are never seen in training.
Writes a ready-to-train Ultralytics dataset (images/{train,val},
labels/{train,val}, dataset.yaml).

Usage:
    python scripts/generate_dataset_v2.py --count 6000 --out data/skymap_v1
    python scripts/generate_dataset_v2.py --count 600 --out data/smoke --workers 2
    python scripts/generate_dataset_v2.py --count 6000 --out data/delhi_v1 \\
        --config config/scene_packs/delhi.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from skymap.camera import Camera  # noqa: E402
from skymap.classes import CLASSES  # noqa: E402
from skymap.render import Renderer  # noqa: E402
from skymap.world import Box, Prism, World, build_world  # noqa: E402

# Training-time agent density: more birds/drones than a typical day so the
# model sees enough rare-but-critical examples.
TRAIN_AGENT_DEFAULTS = {
    "birds_min": 12, "birds_max": 40,
    "drones_min": 10, "drones_max": 24,
    "people_per_100m_road": 7.0,
    "rooftop_person_probability": 0.15,
}


def _translate(obj, dx, dy, dz):
    dx, dy, dz = float(dx), float(dy), float(dz)
    for p in obj.parts:
        if isinstance(p, (Box, Prism)):
            p.cx += dx
            p.cy += dy
            p.z0 += dz
    cx, cy, cz = obj.center
    obj.center = (cx + dx, cy + dy, cz + dz)


def _bring_into_view(world: World, cam: Camera, rng: random.Random, k: int) -> None:
    """Move k airborne agents into the camera's field of view at 6–70 m range."""
    birds = [o for o in world.objects if o.cls == "bird"]
    drones = [o for o in world.objects if o.cls == "drone"]
    rng.shuffle(birds)
    rng.shuffle(drones)
    chosen = []
    for _ in range(k):   # balance: drones are rarer in the world, pick them half the time
        pool = drones if (rng.random() < 0.5 and drones) else birds
        if pool:
            chosen.append(pool.pop())
    for o in chosen:
        dist = rng.uniform(6, 70) if o.cls == "bird" else rng.uniform(8, 90)
        u = rng.uniform(0.1, 0.9) * cam.width
        v = rng.uniform(0.05, 0.6) * cam.height
        d = cam.ray(u, v)
        target = cam.C + d * dist
        if target[2] < 3:
            continue
        _translate(o, *(target - o.center))


def _sample_camera(world: World, rng: random.Random, view: str, imgsz: int, hfov: float) -> Camera:
    half = world.size / 2 * 0.9
    for _ in range(50):
        if view == "nadir":
            if world.safe_zones and rng.random() < 0.55:
                z = rng.choice(world.safe_zones)
                x, y = z.cx + rng.uniform(-6, 6), z.cy + rng.uniform(-6, 6)
            else:
                x, y = rng.uniform(-half, half), rng.uniform(-half, half)
            alt = world.ground_height(x, y) + rng.uniform(10, 55)
            pitch = math.radians(-90 + rng.uniform(0, 25))
        else:
            x, y = rng.uniform(-half, half), rng.uniform(-half, half)
            alt = rng.uniform(8, 70)
            pitch = math.radians(rng.uniform(-30, -2))
        if alt < world.ground_height(x, y) + 4:
            continue
        return Camera(x, y, alt, rng.uniform(0, 2 * math.pi), pitch, imgsz, imgsz, hfov)
    return Camera(0, 0, 60, 0, -math.pi / 2, imgsz, imgsz, hfov)


def _render_world(job: dict) -> dict:
    """Worker: build one city, render N views, write files. Returns stats."""
    cfg, k, out, subset = job["cfg"], job["k"], Path(job["out"]), job["subset"]
    rng = random.Random(job["seed"])
    world = build_world(cfg, size=job["world_size"], seed=job["seed"])
    renderer = Renderer(label_max_dist=job["label_max_dist"])
    counts: Counter = Counter()
    written = 0
    for v in range(job["views"]):
        idx = job["start_index"] + v
        if idx >= job["count"]:
            break
        world.step(rng.uniform(0.0, 3.0), rng)
        view = "nadir" if rng.random() < job["nadir_frac"] else "forward"
        cam = _sample_camera(world, rng, view, job["imgsz"], job["hfov"])
        if view == "forward" and rng.random() < 0.7:
            _bring_into_view(world, cam, rng, rng.randint(1, 5))
        elif view == "nadir" and rng.random() < 0.3:
            _bring_into_view(world, cam, rng, rng.randint(1, 3))
        res = renderer.render(world, cam, rng)
        stem = f"skymap_{idx:07d}"
        ext = job["ext"]
        img_path = out / "images" / subset / f"{stem}.{ext}"
        if ext == "jpg":
            res.image.save(img_path, quality=92)
        else:
            res.image.save(img_path)
        with open(out / "labels" / subset / f"{stem}.txt", "w") as f:
            for cls, xc, yc, w, h in res.labels:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                counts[cls] += 1
        written += 1
    return {"written": written, "counts": dict(counts), "subset": subset}


def main() -> None:
    p = argparse.ArgumentParser(description="SkyMap v2 dataset generator (9 classes, multi-view).")
    p.add_argument("--count", type=int, default=6000, help="Total images.")
    p.add_argument("--out", type=Path, default=Path("data/skymap_v1"))
    p.add_argument("--config", type=Path, default=Path("config/scene_config.yaml"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--val-frac", type=float, default=0.12)
    p.add_argument("--views-per-world", type=int, default=10)
    p.add_argument("--world-size", type=float, default=180.0)
    p.add_argument("--nadir-frac", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--hfov", type=float, default=70.0)
    p.add_argument("--label-max-dist", type=float, default=220.0)
    p.add_argument("--ext", choices=["jpg", "png"], default="jpg")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    # Training floor: a city pack can ask for MORE agents, never fewer.
    agents = dict(cfg.get("agents") or {})
    for k, v in TRAIN_AGENT_DEFAULTS.items():
        agents[k] = max(agents.get(k, v), v)
    cfg["agents"] = agents

    for s in ("train", "val"):
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)

    n_worlds = math.ceil(args.count / args.views_per_world)
    n_val_worlds = max(1, round(n_worlds * args.val_frac)) if args.val_frac > 0 else 0
    jobs = []
    for k in range(n_worlds):
        jobs.append({
            "cfg": cfg, "k": k, "out": str(args.out),
            "subset": "val" if k < n_val_worlds else "train",
            "seed": args.seed * 100_003 + k,
            "views": args.views_per_world, "start_index": k * args.views_per_world,
            "count": args.count, "world_size": args.world_size,
            "nadir_frac": args.nadir_frac, "imgsz": args.imgsz, "hfov": args.hfov,
            "label_max_dist": args.label_max_dist, "ext": args.ext,
        })

    print(f"[skymap] {args.count} images = {n_worlds} cities x {args.views_per_world} views "
          f"({n_val_worlds} val cities) | workers={args.workers} | config={args.config}")
    t0 = time.time()
    totals: Counter = Counter()
    per_subset: Counter = Counter()
    done = 0
    if args.workers <= 1:
        results = (_render_world(j) for j in jobs)
        iterator = results
    else:
        ex = ProcessPoolExecutor(max_workers=args.workers)
        futs = [ex.submit(_render_world, j) for j in jobs]
        iterator = (f.result() for f in as_completed(futs))
    for r in iterator:
        done += r["written"]
        per_subset[r["subset"]] += r["written"]
        for c, n in r["counts"].items():
            totals[int(c)] += n
        if done % max(1, args.views_per_world * 20) < args.views_per_world or done == args.count:
            rate = done / max(1e-6, time.time() - t0)
            print(f"  {done}/{args.count} images  ({rate:.1f} img/s)")
    if args.workers > 1:
        ex.shutdown()

    (args.out / "dataset.yaml").write_text(
        "# Auto-generated by scripts/generate_dataset_v2.py\n"
        f"path: {args.out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    stats = {
        "images": done, "train": per_subset["train"], "val": per_subset["val"],
        "instances": {CLASSES[c]: totals[c] for c in range(len(CLASSES))},
        "seconds": round(time.time() - t0, 1),
        "config": str(args.config),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[skymap] Done in {stats['seconds']}s -> {args.out}")
    for name, n in stats["instances"].items():
        print(f"    {name:16s} {n}")


if __name__ == "__main__":
    main()
