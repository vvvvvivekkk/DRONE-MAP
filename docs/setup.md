# DRONE-MAP — Setup Guide

Tested on Linux, macOS, Windows (via WSL2 recommended).

## Prerequisites

- Python 3.10, 3.11, or 3.12
- Blender 4.0+ (https://www.blender.org/download/)
- Git
- For training: NVIDIA GPU with CUDA 12+ (RTX 4060 8GB is the dev baseline)
- Docker + Docker Compose (optional, for the inference stack)

## 1. Clone and install core

```
git clone https://github.com/vvvvvivekkk/DRONE-MAP.git
cd DRONE-MAP
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## 2. Install Blender's own Python deps

Blender ships its own Python. The scene generator needs `pyyaml` inside Blender's Python.

Find Blender's python executable:

- Linux: `/usr/share/blender/4.x/python/bin/python3.11`
- macOS: `/Applications/Blender.app/Contents/Resources/4.x/python/bin/python3.11`
- Windows: `C:\Program Files\Blender Foundation\Blender 4.x\4.x\python\bin\python.exe`

Install:

```
<blender-python-path> -m pip install pyyaml
```

## 3. First render — smoke test

```
make validate                    # checks scene config
make generate COUNT=20           # renders 20 images into data/synthetic
make stats OUT=data/synthetic    # summary of what was produced
```

Open one of the PNGs in `data/synthetic/images/` to see your first scene.

## 4. First training run

With the training deps installed:

```
pip install -e ".[train]"
make train
```

Watch metrics in the terminal; if you set `WANDB_API_KEY`, they stream to W&B.

## 5. Export to ONNX

```
WEIGHTS=runs/dronemap/dronemap_run/weights/best.pt
python training/export_onnx.py --weights $WEIGHTS
```

## 6. Run the inference API locally

```
pip install -e ".[inference]"
DRONEMAP_WEIGHTS=$WEIGHTS make serve
```

API lives at http://localhost:8000 — try `curl http://localhost:8000/v1/health`.

## 7. Or spin up with Docker

```
make docker-up
```

## Troubleshooting

**`blender: command not found`** — add Blender to your PATH.

**`No module named yaml` inside the Blender script** — you installed PyYAML to system Python, not Blender's. Repeat step 2.

**`CUDA out of memory` while training** — reduce batch size: `python training/train.py --batch 8`.

**ONNX export fails** — upgrade ultralytics: `pip install -U ultralytics`.

**API returns 503** — no model loaded. Set `DRONEMAP_WEIGHTS` to an existing .onnx file.
