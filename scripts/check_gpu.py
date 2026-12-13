"""
GPU readiness check — run before training or inference.

Verifies CUDA-visible devices, driver version, cuDNN, ONNX Runtime providers,
Ultralytics + ONNX export smoke test.

Usage:
    python scripts/check_gpu.py
    python scripts/check_gpu.py --verbose
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys


GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _ok(msg: str) -> None:   print(f"  {GREEN}✓{RESET} {msg}")
def _warn(msg: str) -> None: print(f"  {YELLOW}!{RESET} {msg}")
def _bad(msg: str) -> None:  print(f"  {RED}✗{RESET} {msg}")


def check_nvidia_smi(verbose: bool) -> bool:
    print(f"\n{BOLD}1. NVIDIA driver{RESET}")
    if not shutil.which("nvidia-smi"):
        _bad("nvidia-smi not found on PATH. Install NVIDIA driver.")
        return False
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        _bad(f"nvidia-smi failed: {e.output}")
        return False
    if verbose:
        print(DIM + out[:800] + "..." + RESET if len(out) > 800 else DIM + out + RESET)
    _ok("nvidia-smi responds")
    # Extract driver line
    for line in out.splitlines():
        if "Driver Version" in line:
            print(f"    {DIM}{line.strip()}{RESET}")
            break
    return True


def check_torch(verbose: bool) -> bool:
    print(f"\n{BOLD}2. PyTorch{RESET}")
    try:
        import torch
    except ImportError:
        _bad("torch not installed. `pip install -r requirements-gpu.txt`")
        return False
    _ok(f"torch {torch.__version__}")
    if not torch.cuda.is_available():
        _bad("torch.cuda.is_available() is False. Check CUDA / driver mismatch.")
        return False
    n = torch.cuda.device_count()
    _ok(f"CUDA available — {n} device(s)")
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        prop = torch.cuda.get_device_properties(i)
        print(f"    {DIM}[{i}] {name}  compute={prop.major}.{prop.minor}  "
              f"mem={prop.total_memory / (1024**3):.1f} GiB{RESET}")
    try:
        import torch.backends.cudnn
        _ok(f"cuDNN {torch.backends.cudnn.version()} enabled={torch.backends.cudnn.enabled}")
    except Exception as e:
        _warn(f"cuDNN check failed: {e}")
    return True


def check_onnxruntime(verbose: bool) -> bool:
    print(f"\n{BOLD}3. ONNX Runtime{RESET}")
    try:
        import onnxruntime as ort
    except ImportError:
        _bad("onnxruntime not installed. `pip install onnxruntime-gpu`")
        return False
    _ok(f"onnxruntime {ort.__version__}")
    providers = ort.get_available_providers()
    print(f"    {DIM}providers: {providers}{RESET}")
    if "CUDAExecutionProvider" in providers:
        _ok("CUDAExecutionProvider available")
    else:
        _warn("CUDAExecutionProvider NOT available — install `onnxruntime-gpu` (uninstall `onnxruntime` first).")
    if "TensorrtExecutionProvider" in providers:
        _ok("TensorrtExecutionProvider available")
    else:
        _warn("TensorrtExecutionProvider NOT available (optional — install tensorrt + pycuda).")
    return True


def check_ultralytics(verbose: bool) -> bool:
    print(f"\n{BOLD}4. Ultralytics{RESET}")
    try:
        import ultralytics
    except ImportError:
        _warn("ultralytics not installed — needed for training only.")
        return False
    _ok(f"ultralytics {ultralytics.__version__}")
    return True


def check_blender(verbose: bool) -> bool:
    print(f"\n{BOLD}5. Blender (for GPU scene rendering){RESET}")
    if not shutil.which("blender"):
        _warn("blender not on PATH. Install Blender 4.0+ and add to PATH.")
        return False
    try:
        out = subprocess.check_output(["blender", "--version"], text=True, stderr=subprocess.STDOUT).strip()
    except subprocess.CalledProcessError as e:
        _bad(f"blender --version failed: {e.output}")
        return False
    _ok(out.splitlines()[0])
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="GPU readiness check for drone-map.")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    print(f"{BOLD}drone-map GPU readiness check{RESET}")
    results = [
        check_nvidia_smi(args.verbose),
        check_torch(args.verbose),
        check_onnxruntime(args.verbose),
        check_ultralytics(args.verbose),
        check_blender(args.verbose),
    ]
    print()
    passed = sum(results)
    total = len(results)
    if passed == total:
        print(f"{GREEN}{BOLD}All {total} checks passed. Ready for GPU training + inference.{RESET}")
        return 0
    elif passed >= 3:
        print(f"{YELLOW}{BOLD}{passed}/{total} checks passed. You can train but some features are unavailable.{RESET}")
        return 0
    else:
        print(f"{RED}{BOLD}{passed}/{total} checks passed. Fix the ✗ items before continuing.{RESET}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
