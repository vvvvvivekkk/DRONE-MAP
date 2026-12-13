# DRONE-MAP

Procedural virtual maps for delivery-drone perception.
Starter task: **urban landing zone detection** (safe vs. blocked rooftops and open spaces).

Final year project / research direction — same procedural generation + YOLO + sim-to-real pipeline as the sibling agri project, but for the Indian delivery-drone problem.

**Sibling project:** [agri-sync](https://github.com/vvvvvivekkk/agri-sync) — procedural scene generator for agri-drone perception (rice paddy + weed detection).

---

## What this will do

1. **Blender scripts** build 3D urban scenes — Indian rooftops, slums, streets, open spaces, power lines, trees — using procedural rules + free assets + OpenStreetMap data.
2. For each rendered image, the script writes a **segmentation mask** or **YOLO-format bounding boxes** marking safe landing zones vs. obstacles.
3. **Training script** fine-tunes a YOLO or segmentation model on the synthetic images.
4. **Evaluation script** measures the sim-to-real gap on real drone photos.

The trained model is what a delivery drone (think Skye Air, Garuda Aerospace, TSAW) would run on-board to decide where it's safe to drop a package.

---

## Why this problem

- Indian delivery drone market: ~900 startups, ~$1.39B projected by 2030.
- [Skye Air](https://www.skyeair.com) raised $9M Series B in March 2026 and is live in Gurugram with doorstep deliveries.
- [Garuda Aerospace](https://www.garudaaerospace.com) aims to deploy 6,000–8,000 delivery drones across 400 districts.
- The hard unsolved problem: **where does the drone drop the package?** Indian rooftops are chaotic — water tanks, laundry lines, tarpaulins, satellite dishes. GPS alone is not enough.
- Synthetic data gives us the labels without flying for months.

---

## Project status

**Dec 2026 — planning phase.**

What exists:
- Repo scaffold + sibling-project linking.
- Research + reading list shared with [agri-sync](https://github.com/vvvvvivekkk/agri-sync).

What's next (sequencing after agri-sync ships its first results):
1. Fork agri-sync scaffold → swap crop scenes for urban scenes.
2. Pull OpenStreetMap data for a Hyderabad or Gurugram neighborhood using the Blosm Blender plugin.
3. Populate with free rooftop, water-tank, and vehicle 3D assets.
4. Generate 10,000 scenes with safe/blocked landing-zone labels.
5. Train YOLO or Segformer; benchmark on real drone photos (Tello flights + UAVid public dataset).
6. Measure sim-to-real gap for Indian urban conditions.

---

## Planned folder structure

```
drone-map/
├── blender_scripts/      # Procedural urban scene generation
│   └── generate_scene.py (TODO)
├── training/             # YOLO / Segformer training + evaluation
├── config/
│   └── scene_config.yaml # City params, building density, lighting
├── data/
│   ├── synthetic/        # Generated images + labels (gitignored)
│   ├── real/             # Real drone photos for benchmark
│   └── assets/           # 3D building, vehicle, tree models
└── docs/
    ├── roadmap.md        # 5-month plan
    └── papers.md         # Reference reading list
```

---

## Related work

- [Safe Landing Zone Detection from Synthetic Data (arXiv 2412.15486)](https://arxiv.org/html/2412.15486v1) — direct prior work. U-Net trained on procedurally-generated landing scenes.
- [Synthetic-to-Real Pipeline for Safe Landing (arXiv 2606.14767)](https://arxiv.org/pdf/2606.14767) — Transformer-based OneFormer, photorealistic urban environments.
- [VTOL Vision-Based Landing (arXiv 2412.08102)](https://arxiv.org/pdf/2412.08102) — YOLO for helipad detection, synthetic data augmentation.
- [SafeUAV (ECCV workshops 2018)](https://openaccess.thecvf.com/content_ECCVW_2018/papers/11130/Marcu_SafeUAV_Learning_to_estimate_depth_and_safe_landing_areas_for_ECCVW_2018_paper.pdf) — foundational paper, synthetic aerial dataset for safe-landing segmentation.
- [AeroVerse UAV-Agent Benchmark (arXiv 2408.15511)](https://arxiv.org/pdf/2408.15511) — Unreal Engine 4 + AirSim for urban drone sim.
- [Immersive 3D DaaS Simulator (arXiv 2310.19199)](https://arxiv.org/html/2310.19199) — Unity-based drone-as-a-service urban sim.

## Sibling project

- [agri-sync](https://github.com/vvvvvivekkk/agri-sync) — procedural rice paddy + weed detection. Ship this first, then port the pipeline here.
