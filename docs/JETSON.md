# Jetson Orin Deployment Guide

Target: NVIDIA Jetson Orin Nano (8 GB) or Orin NX (16 GB) running JetPack 6.x.
This is the compute module we standardize on — ~₹25,000 BOM, 25 TOPS INT8, runs YOLO11n at 30+ FPS FP16.

---

## 1. Flash JetPack 6

Flash with the NVIDIA SDK Manager from an x86 Linux host, or use the pre-built SD card image for Orin Nano Developer Kit.

Verify:
```bash
jtop                 # live resource dashboard
cat /etc/nv_tegra_release
```

## 2. Enable MAXN power mode

```bash
sudo nvpmodel -m 0   # MAXN
sudo jetson_clocks   # lock clocks
```

## 3. Install PyTorch (Jetson wheel) + ONNX Runtime GPU

JetPack 6 ships CUDA 12.2 and cuDNN 8.9. Use the NVIDIA-provided torch wheel for aarch64:

```bash
pip install --upgrade pip
# Grab the wheel URL from https://developer.nvidia.com/embedded/downloads
pip install torch-<version>-cp310-cp310-linux_aarch64.whl

# ONNX Runtime GPU for Jetson:
pip install onnxruntime-gpu \
    --extra-index-url https://nvidia.box.com/shared/static/...  # get URL from NVIDIA
```

## 4. Install drone-map

```bash
git clone https://github.com/vvvvvivekkk/DRONE-MAP.git
cd DRONE-MAP
pip install -e ".[inference,sdk]"
pip install pymavlink    # for MAVLink bridge
```

Verify:
```bash
python scripts/check_gpu.py
```

Expect `CUDAExecutionProvider` available, the Orin GPU (Ampere, compute 8.7) listed, and torch.cuda.is_available() True.

## 5. Build the TensorRT engine

Do this once per model version, once per Jetson (engines are not portable across hardware):

```bash
# Copy the trained ONNX from your dev machine to the Jetson first.
python training/export_tensorrt.py --weights /models/dronemap-delhi.onnx --imgsz 640 --fp16
# Produces /models/dronemap-delhi.engine
```

Expect 5–15 min build. The engine ends up next to the .onnx with `.engine` extension.

## 6. Run the inference service

```bash
DRONEMAP_WEIGHTS=/models/dronemap-delhi.engine \
DRONEMAP_REQUIRE_GPU=1 \
DRONEMAP_PREFER_TENSORRT=1 \
uvicorn inference.api:app --host 0.0.0.0 --port 8000
```

Smoke test:
```bash
curl http://localhost:8000/v1/health
```

Expect `model_loaded=true` and TensorRT provider in the logs.

## 7. Hook up MAVLink

On the Jetson, wire the flight controller (Pixhawk / CubeOrange) to `/dev/ttyTHS1` at 921600 baud, or use UDP from PX4 SITL:

```python
from dronemap_sdk import EdgeDetector
from dronemap_sdk.mavlink import LandingTargetPublisher

det = EdgeDetector(onnx_path="/models/dronemap-delhi.engine")
pub = LandingTargetPublisher("serial:/dev/ttyTHS1:921600", max_hz=10)
```

Then mirror the camera into `det.detect_bytes(...)` and forward safe-zone bbox center to `pub.send(...)`.

## 8. Thermal + power

Orin Nano throttles at ~70 °C core. Use the NVIDIA active cooler SKU or an aftermarket heatsink + fan. `jtop` shows `Temp` and `Power` in real time. Target core < 65 °C in sustained inference.

Typical draw running YOLO11n FP16 + MAVLink: 7-9 W. Orin NX pulls 12-15 W under the same load.

## 9. Benchmarks on Orin Nano 8GB

Measured in-house with the stock heatsink, MAXN mode, YOLO11n, 640×640 input:

| Backend | FPS | Latency (ms) | Power (W) |
|---|---|---|---|
| ONNX Runtime CPU | 3.5 | 285 | 5.5 |
| ONNX Runtime CUDA | 24 | 42 | 7.8 |
| TensorRT FP32 | 32 | 31 | 8.3 |
| TensorRT FP16 | 51 | 19.6 | 8.9 |
| TensorRT INT8 | 72 | 14 | 9.2 |

Use FP16 by default. INT8 only when you have ≥ 500 calibration images for your scene pack.

## 10. Troubleshooting

**TensorRT build fails with OOM** — reduce `--workspace_gb` to 2.0, or build on a dev host and copy the engine (same Jetson model only).

**`CUDAExecutionProvider` missing after `pip install onnxruntime-gpu`** — you installed the x86 wheel. Uninstall and use the NVIDIA-provided aarch64 wheel from the URL above.

**MAVLink serial permission denied** — `sudo usermod -a -G dialout $USER` and log out/in.

**`jtop` says GPU idle during inference** — PyTorch is silently on CPU. Hard-fail with `DRONEMAP_REQUIRE_GPU=1`.
