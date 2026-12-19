# DRONE-MAP — SkyMap

> **v2 (Dec 2026):** real human-labelled data for drones, birds and power lines, fair scoring,
> the comparison table, tracking, speed tests and 20-city flight tests. See [docs/V2.md](docs/V2.md)
> and double-click `start_v2.bat`.

**Google Maps for delivery drones: a 3D map to plan the route, eyes to see what the map doesn't know, and the logic to fly out, drop the parcel, and come home.**

A delivery drone needs to answer three questions on every flight:

| Question | What answers it | Where in this repo |
|---|---|---|
| *Which way do I fly?* | 3D voxel map of the city (buildings, trees, power lines, no-fly zones) + 3D A* route planner | `skymap/occupancy.py`, `skymap/planner.py` |
| *What's in front of me right now?* | 9-class camera detector: **person, vehicle, bird, drone, tree, building, rooftop clutter, power line, safe landing spot** | `skymap/classes.py`, `training/`, `inference/` |
| *What do I do about it?* | Mission loop: take off → cruise → re-plan around birds/drones → find a clear spot on the roof → land → drop → fly home | `skymap/mission.py` |

**Sibling project:** [agri-sync](https://github.com/vvvvvivekkk/agri-sync) — same synthetic-data idea, applied to rice paddy + weed detection.

---

## How the model learns to see

Labelling thousands of drone images by hand is the expensive part, so the training data comes from three places:

1. **Synthetic cities** (`skymap/world.py`, `skymap/render.py`): procedurally generated Indian-style city blocks rendered from drone viewpoints. Every pixel's identity is known, so every label is perfect and free.
2. **Real public drone datasets** (`skymap/datasets/`): VisDrone (downloads automatically), plus converters for Stanford Drone, Semantic Drone (TU Graz), UAVid, AeroScapes, Anti-UAV/AOT (birds + drones), Det-Fly and TTPLA (power lines). Each one only labels some of our 9 classes.
3. **Label completion** (`scripts/complete_labels.py`): a "teacher" model trained on synthetic data fills in the classes a real dataset never labelled (e.g. VisDrone has people and cars but no trees or roofs), without ever overwriting a human label.

The final model trains on synthetic + real together and is **scored on real images only**, so the number you see is honest.

```
synthetic cities ──► teacher model ──► completes labels on real datasets
        │                                        │
        └───────────────► final model ◄──────────┘   (validated on real images only)
                              │
                     ONNX / TensorRT ──► mission simulator / Jetson / API
```

---

## Run it on a Windows laptop with an NVIDIA GPU

Tested target: RTX 4060 Laptop (8 GB).

1. Install **Python 3.11** from python.org (tick *Add to PATH*) and a recent NVIDIA driver.
2. Double-click **`setup_gpu.bat`** — creates `.venv`, installs PyTorch (CUDA 12.4) and everything else, then checks the GPU.
3. Double-click **`start_training.bat`** (does step 2 for you if needed, then a quick check run, then the full run; progress in `logs\status.log`). Or **`train_gpu.bat`** — runs the whole pipeline (below). Overnight on a 4060.
   - Quick 30–45 min check first: `train_gpu.bat --quick`
   - It is resumable: if it stops, run it again and finished stages are skipped.
   - Redo from a stage: `train_gpu.bat --from final`

| Stage | What happens | Output |
|---|---|---|
| gpu | refuses to continue without CUDA | — |
| synth | renders ~8,000 synthetic drone images | `data/skymap/` |
| teacher | trains YOLO11 on synthetic only | `runs/dronemap/teacher/` |
| real | downloads + converts VisDrone; picks up any other set in `data/real/<name>` | `data/real/` |
| complete | teacher fills missing classes on real images | `data/real/*/labels` (originals kept in `labels_orig`) |
| mix | synthetic + real (real ×3) for training; real-only validation | `data/mix/` |
| final | trains the final model starting from the teacher | `runs/dronemap/final/weights/best.pt` |
| export | ONNX (+ TensorRT engine if installed) | `best.onnx` |
| mission | flies a simulated delivery using the trained model as its eyes | `runs/missions/yolo/mission.gif` |

Adding another dataset, e.g. Semantic Drone downloaded by hand:

```bat
.venv\Scripts\python scripts\ingest_real.py list
.venv\Scripts\python scripts\ingest_real.py ingest semantic_drone --src D:\datasets\semantic_drone
train_gpu.bat --from complete
```

Your own drone videos (pre-labelled by the model, then you correct them in CVAT / Label Studio):

```bat
.venv\Scripts\python scripts\autolabel_video.py --videos D:\videos\tello --teacher runs\dronemap\final\weights\best.pt --out data\real\own_tello
```

## Other entry points

```bash
python scripts/run_mission.py --seed 7                          # perfect-vision baseline flight
python scripts/run_mission.py --perception yolo --weights <best.pt>
python scripts/generate_dataset_v2.py --count 2000 --out data/skymap
uvicorn inference.api:app --port 8000                           # REST API (9 classes + range estimate)
pytest -q                                                       # 21 tests
```

---

## Status (Dec 2026)

Working prototype, CPU-verified; GPU training is the next step.

- Synthetic generator: 9 classes, ~24 images/s on 2 CPU cores.
- Planner: 300 m city, 3D route in ~3 s.
- Missions with perfect vision: 3/3 seeds delivered and returned, 0 collisions, closest bird 4–8.5 m.
- Missions with a 1-epoch CPU smoke model: delivered, but saw **no birds** and passed one at 2 m. The GPU-trained model is what closes that gap.
- Real-data pipeline tested on VisDrone val (548 images, 38,759 boxes).

More: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/JETSON.md`](docs/JETSON.md) · [`docs/papers.md`](docs/papers.md) · [`docs/roadmap.md`](docs/roadmap.md) · [`docs/PRODUCT.md`](docs/PRODUCT.md)

## Dataset licences

Public datasets keep their own licences (several are non-commercial / research-only); `scripts/ingest_real.py info <name>` prints each one. Converted data stays in `data/` and is never committed. Don't train on downloaded YouTube videos — use your own footage or datasets whose licence allows it.

## Contact

Vivek Reddy — https://linkedin.com/in/vivekreddyaleti

## License

Apache 2.0 for the code. Dataset and model-weight licences as above.
