# DRONE-MAP

**Synthetic-data-driven perception for Indian delivery drones.**

We give Indian delivery-drone operators the perception layer they can't build themselves — safe landing-zone detection and obstacle avoidance trained on procedurally-generated Indian urban scenes.

**Sibling project:** [agri-sync](https://github.com/vvvvvivekkk/agri-sync) — same pipeline, applied to rice paddy + weed detection for agri drones.

---

## Why this exists

Indian drone delivery is scaling (Skye Air, Garuda Aerospace, TSAW, TechEagle, Vecros). Every operator hits the same wall: **their drone can't see Indian urban environments well enough to drop a package safely.** GPS is accurate to ~5m; rooftops are chaos (water tanks, laundry, tarpaulins, satellite dishes); Western datasets don't contain Indian semantics; collecting real labeled data is prohibitively expensive.

We solve one layer, deeply: **procedurally-generate labeled Indian urban scenes, train perception models on them, ship ONNX exports that run at 30 FPS on Jetson Orin, wrap it in an SDK drone ops teams can integrate in days.**

See [`docs/PRODUCT.md`](docs/PRODUCT.md) for the full product thesis, ICP, pricing, and 24-month roadmap.

---

## What's in this repo

```
drone-map/
├── blender_scripts/       # Procedural scene generation (Blender + Python)
│   └── generate_scene.py
├── config/
│   └── scene_config.yaml  # Scene DSL — buildings, rooftops, obstacles, camera, lighting
├── scripts/
│   └── generate_dataset.py  # Production CLI: validate, generate, stats (resumable)
├── training/
│   ├── train.py           # YOLO11 training loop (W&B optional)
│   ├── evaluate.py        # Sim vs. real benchmark runner
│   ├── export_onnx.py     # Export for edge deploy (ONNX, TensorRT)
│   └── dataset.yaml       # YOLO dataset config
├── inference/
│   ├── api.py             # FastAPI inference service
│   ├── schemas.py         # Pydantic request/response models
│   ├── runtime.py         # ONNX Runtime wrapper
│   └── Dockerfile         # Containerized service
├── sdk/
│   └── dronemap_sdk/      # Customer-facing Python SDK (cloud + edge modes)
├── deployment/
│   └── docker-compose.yml # Local dev stack
├── tests/                 # pytest unit tests
├── docs/
│   ├── PRODUCT.md         # Product thesis (read first)
│   ├── ARCHITECTURE.md    # System design
│   ├── roadmap.md         # Quarterly engineering plan
│   ├── setup.md           # Local dev install
│   └── papers.md          # Reading list
├── .github/workflows/
│   └── ci.yml             # Lint + typecheck + tests + Docker build on PR
├── pyproject.toml         # Python packaging (install `dronemap`)
├── Makefile               # make generate / train / serve / docker-up / ...
├── requirements.txt       # Training deps
└── requirements-inference.txt  # Slim inference-only deps
```

---

## Quick start (5 minutes)

```bash
# Clone + venv
git clone https://github.com/vvvvvivekkk/DRONE-MAP.git
cd DRONE-MAP
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Install PyYAML inside Blender's own Python (see docs/setup.md step 2)

# Render 20 sample scenes
make validate
make generate COUNT=20

# Check what you got
make stats OUT=data/synthetic

# Train (needs GPU + ultralytics)
pip install -e ".[train]"
make train

# Export + serve
python training/export_onnx.py --weights runs/dronemap/dronemap_run/weights/best.pt
pip install -e ".[inference]"
make serve     # → http://localhost:8000/docs
```

Full step-by-step in [`docs/setup.md`](docs/setup.md).

---

## Example — calling the inference API

```python
from dronemap_sdk import Client

with Client(api_key="sk-...", base_url="http://localhost:8000") as c:
    result = c.detect_file("drone_frame.jpg", altitude_m=25.0)
    print(f"Found {len(result.safe_zones)} safe landing zones")
    print(f"Avoid {len(result.obstacles)} obstacles")
    print(f"Inference took {result.inference_ms:.1f} ms")
```

Or on-device (Jetson Orin):

```python
from dronemap_sdk import EdgeDetector

det = EdgeDetector(onnx_path="/models/dronemap-v0.1.onnx")
detections, latency, _ = det.detect_file("/dev/shm/camera.jpg")
```

---

## Architecture at a glance

```
Scene YAML  →  Blender job  →  labeled images  →  YOLO training
                                                          ↓
                                                     ONNX export
                                                          ↓
                                      ┌──────────────┴──────────────┐
                                      ↓                             ↓
                              FastAPI service                Jetson Orin
                              (cloud mode)                   (edge mode)
                                      ↓                             ↓
                                      └──────── SDK ────────────────┘
                                                          ↓
                                          Customer drone's flight controller
                                                  (MAVLink LANDING_TARGET)
```

Full system design in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Status

Alpha scaffold (Dec 2026). Generator runs end-to-end. Baseline model not yet trained. First paying customer target: Q1 2028. See [`docs/roadmap.md`](docs/roadmap.md) for quarterly milestones.

## Contributing

This is Vivek Reddy's project, currently solo. If you're an Indian drone-ops engineer and want to pilot an early version, reach out: https://linkedin.com/in/vivekreddyaleti

## License

Apache 2.0 (open source generator and SDK). Model weights and premium scene packs licensed separately — see [`docs/PRODUCT.md`](docs/PRODUCT.md).
