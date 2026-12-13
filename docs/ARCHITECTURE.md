# DRONE-MAP — System Architecture

**Reader:** engineers joining the team.
**Prerequisite:** read [PRODUCT.md](PRODUCT.md) first — this doc assumes you know who the customer is.

---

## 1. High-level topology

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        OUR SIDE (dronemap.ai)                           │
│                                                                          │
│   ┌──────────────────┐     ┌──────────────────┐    ┌─────────────────┐  │
│   │  Scene Studio    │     │  Data Pipeline   │    │  Model Registry │  │
│   │  (procedural     │ --> │  (Blender jobs   │ -->│  (MLflow +      │  │
│   │   scene YAML)    │     │   on K8s / local)│    │   HF Hub)       │  │
│   └──────────────────┘     └──────────────────┘    └─────────────────┘  │
│                                                            │             │
│                                                            v             │
│   ┌──────────────────┐     ┌──────────────────┐    ┌─────────────────┐  │
│   │  Benchmark DB    │ <-- │  Training Runner │ <--│  Dataset Store  │  │
│   │  (real images    │     │  (Ultralytics    │    │  (HF Datasets / │  │
│   │   + eval harness)│     │   YOLO + W&B)    │    │   S3)           │  │
│   └──────────────────┘     └──────────────────┘    └─────────────────┘  │
│           │                        │                       │             │
│           │                        │                       │             │
│           v                        v                       v             │
│   ┌────────────────────────────────────────────────────────────────┐    │
│   │              Inference Service (FastAPI + gRPC)                │    │
│   │              Cloud deployment on AWS/GCP                       │    │
│   └────────────────────────────────────────────────────────────────┘    │
│                                                                          │
└─────────────────────────────┬────────────────────────────────────────────┘
                              │ REST / gRPC over mTLS
                              │ (optional: fully on-device, no network)
                              v
┌─────────────────────────────────────────────────────────────────────────┐
│                    CUSTOMER SIDE (drone operator)                       │
│                                                                          │
│   ┌──────────────────┐     ┌──────────────────┐    ┌─────────────────┐  │
│   │  Our Python SDK  │ --> │  Jetson Orin on  │ -->│  Flight         │  │
│   │  (dronemap-sdk)  │     │  the drone       │    │  controller     │  │
│   │                  │     │  (ONNX runtime)  │    │  (MAVLink)      │  │
│   └──────────────────┘     └──────────────────┘    └─────────────────┘  │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## 2. Component responsibilities

### 2.1 Scene Studio
- **What:** A YAML DSL (domain-specific language) describing procedural rules for a city, crop, or environment. Human-editable.
- **Where it lives:** `config/scene_config.yaml` + future `scene_packs/*.yaml`
- **Example scenes:** Delhi rooftop pack, Chennai coastal pack, Hyderabad peri-urban pack.
- **Not responsible for:** rendering (that's the pipeline).

### 2.2 Data Pipeline
- **What:** Headless Blender jobs that take a scene config + a count and produce labeled images + YOLO label files.
- **Where it lives:** `blender_scripts/generate_scene.py` + orchestration CLI in `scripts/generate_dataset.py`.
- **Prod requirements:**
  - Resumable (if a 50K batch dies at image 37K, resume from 37K+1).
  - Deterministic from a seed (reproducibility for benchmarks).
  - Parallelizable across GPU workers (one Blender per GPU).
- **Deployment:** Local dev first; Kubernetes batch jobs on Hetzner/AWS Spot for scale.
- **Output format:** Ultralytics-compatible (images/ + labels/ + dataset.yaml).

### 2.3 Dataset Store
- **What:** Versioned storage of generated datasets + the real benchmark data.
- **MVP:** HuggingFace Datasets (free, public) + local S3-compatible bucket (MinIO).
- **Prod:** S3 with DVC (Data Version Control) for lineage.

### 2.4 Training Runner
- **What:** Ultralytics YOLO training loop, instrumented with Weights & Biases for experiment tracking.
- **Where:** `training/train.py`.
- **Output:** `.pt` checkpoints logged to MLflow model registry, promoted through `dev → staging → prod` tags.
- **Exports:** ONNX, TensorRT engine builds for Jetson Orin / Nano.

### 2.5 Benchmark DB
- **What:** Our real-image evaluation set — initially 500+ photos from Tello flights in Taiwan + Hyderabad; later real customer drone data under NDA.
- **Metric:** mAP@0.5, mAP@0.5:0.95, inference latency, max FPS at target hardware.
- **Gate:** No model gets the `prod` tag without passing a threshold on this benchmark.

### 2.6 Inference Service
- **What:** FastAPI HTTP + gRPC server that wraps the ONNX runtime.
- **Where:** `inference/api.py`.
- **Endpoints:**
  - `POST /v1/detect` — image in, bounding boxes out (JSON).
  - `POST /v1/detect/batch` — batch of images.
  - `GET /v1/health` — liveness.
  - `GET /v1/models` — list available model versions.
  - `GET /metrics` — Prometheus metrics.
- **Scale target:** 100 req/s per container; horizontal scale via k8s HPA.

### 2.7 SDK
- **What:** `dronemap-sdk` Python package the customer installs on their drone's onboard compute.
- **Supports:** sync + async; in-process ONNX inference (edge) OR remote API calls (cloud).
- **MAVLink integration:** publishes `LANDING_TARGET` messages to the flight controller when a safe zone is detected.

## 3. Data flow (one request)

```
1. Drone camera streams 640x640 frame, 30 Hz.
2. Jetson Orin runs our ONNX YOLO11n at ~45 FPS.
3. SDK post-processes: NMS, confidence filter, pixel->world backprojection
   using camera intrinsics + current altitude from flight controller.
4. If >= 1 safe landing zone passes a confidence threshold for N consecutive
   frames, SDK emits a MAVLink LANDING_TARGET message with offsets.
5. Flight controller (PX4 / ArduPilot) executes the final descent.
6. On landing, SDK logs the frame + outcome to our telemetry endpoint
   (if customer opted in). This becomes benchmark data for the next release.
```

## 4. Repo layout

```
drone-map/
├── blender_scripts/        # Procedural scene generation (runs inside Blender)
│   └── generate_scene.py
├── config/
│   └── scene_config.yaml   # Scene DSL
├── scripts/
│   └── generate_dataset.py # Orchestration CLI (typer-based)
├── training/
│   ├── train.py            # YOLO training loop
│   ├── evaluate.py         # Real-world benchmark runner
│   └── export_onnx.py      # Export + optimize for edge
├── inference/
│   ├── api.py              # FastAPI service
│   ├── schemas.py          # Pydantic request/response models
│   ├── Dockerfile
│   └── runtime.py          # ONNX runtime wrapper
├── sdk/
│   └── dronemap_sdk/
│       ├── __init__.py
│       ├── client.py       # Sync + async client
│       ├── edge.py         # In-process ONNX for Jetson
│       └── mavlink.py      # Flight-controller bridge
├── deployment/
│   ├── docker-compose.yml  # Dev stack
│   └── k8s/                # Production manifests (later)
├── tests/
├── benchmarks/             # Real-image eval set (gitignored, DVC-tracked)
├── data/                   # Generated synthetic data (gitignored)
├── docs/
│   ├── PRODUCT.md          # Product thesis
│   ├── ARCHITECTURE.md     # This file
│   ├── CUSTOMERS.md        # ICP, personas, pricing
│   ├── setup.md            # Local dev install
│   ├── roadmap.md          # Quarterly plan
│   └── papers.md           # Reading list
├── pyproject.toml          # Python packaging + deps
├── Makefile                # Common commands (make train, make serve)
├── .github/workflows/
│   └── ci.yml              # Lint + test on PR
├── .gitignore
└── README.md
```

## 5. Key technology choices

| Layer | Tech | Why |
|---|---|---|
| 3D scene gen | Blender 4.0+ (Cycles renderer) | Free, scriptable, used by CropCraft, GPU rendering |
| Procedural DSL | YAML + validation via Pydantic | Human-editable, versionable, type-safe |
| ML framework | Ultralytics YOLO11 | Production-grade, Pythonic, ONNX export built in |
| Experiment tracking | Weights & Biases (free tier) | Industry standard, free for students + solo founders |
| Model registry | MLflow (self-hosted) | Open-source, we control it |
| Inference runtime | ONNX Runtime + TensorRT | Best edge performance on Jetson |
| API framework | FastAPI | Python-native, async, auto OpenAPI docs |
| Validation | Pydantic v2 | Rust-backed, fast, type-safe |
| CLI | Typer | Modern, Pythonic, help text for free |
| Containerization | Docker + docker-compose | Universal |
| Orchestration (later) | Kubernetes (EKS or Hetzner) | When we hit multi-tenant |
| Telemetry | OpenTelemetry → Grafana Cloud | Vendor-neutral |

## 6. What's deferred to v2 / v3

- **Scene DSL editor UI.** For now, engineers edit YAML. v2: web-based scene-pack authoring.
- **Multi-tenant SaaS billing.** For now, enterprise contracts. v2: Stripe metered billing.
- **Live diffusion augmentation.** Cosmos-style WFM augmentation over Blender renders. v2.
- **Multi-modal sensors.** Lidar, thermal. v2 after we master RGB.
- **Full autonomy pipeline.** Perception only. Full autonomy = out of scope.

## 7. Non-negotiables

- Every model that ships to a customer **must** pass the real-world benchmark gate. No exceptions.
- Every PR runs lint + typecheck + unit tests. No "fix it after merge."
- Every API endpoint has an OpenAPI schema and request/response examples.
- Every customer-facing SDK call is logged (customer-side opt-in) for debugging.
- No raw credentials in the repo, ever. All secrets through a secrets manager (AWS Secrets Manager / GCP Secret Manager).
