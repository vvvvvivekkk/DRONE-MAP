# Benchmarks

Real-world evaluation sets that gate what gets promoted to `prod` in the model registry.

| Set | Source | Size | What it measures |
|---|---|---|---|
| `real_v1` | Vivek's own Tello flights (Taiwan + Hyderabad) | 200–500 | First sim-to-real gap number |
| `uavid_sample` | UAVid (open dataset) | ~200 | Public baseline anyone can reproduce |
| `visdrone_sample` | VisDrone (open dataset) | ~300 | Urban variety, small object detection |
| `customer_v1` | Under NDA (post-pilot) | 1,000+ | Proprietary, never redistributed |

See `download_public.py` to pull `uavid_sample` and `visdrone_sample` into `benchmarks/*/`.
`real_v1/` is captured by hand — see `../docs/roadmap.md` Q1 2027.

## Format

Each benchmark directory is Ultralytics-compatible:

```
benchmarks/<name>/
├── dataset.yaml       # paths + class names
├── images/            # .jpg or .png
└── labels/            # .txt YOLO format, one line per box
```

## Running an eval

```
python training/evaluate.py \
    --weights runs/dronemap/.../weights/best.pt \
    --real benchmarks/real_v1/dataset.yaml
```

Writes `benchmark_report.json` next to the weights with synthetic vs. real metrics.

## Promotion gate

A model only becomes `prod` when:

- mAP@0.5 on `real_v1` ≥ 0.6
- mAP@0.5 gap (synthetic − real) ≤ 0.2
- Inference FPS on Jetson Orin Nano ≥ 25
- Confusion matrix shows no systematic failure mode

If any criterion fails, the model stays in `staging` and we iterate.
