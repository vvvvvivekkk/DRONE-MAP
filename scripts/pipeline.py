"""
End-to-end GPU training pipeline for SkyMap ("Google Maps for drones").

One command, resumable: every stage checks whether its output already exists
and skips itself, so if the laptop sleeps or you Ctrl+C, just run it again.

    python scripts/pipeline.py              # full run (overnight on an RTX 4060)
    python scripts/pipeline.py --quick      # ~30-45 min sanity run, small numbers
    python scripts/pipeline.py --from final # redo from a stage onwards

Stages
  1. gpu       check CUDA is visible (refuses to train on CPU)
  2. synth     render synthetic city images with perfect 9-class labels
  3. teacher   train a first model on synthetic data only
  4. real      download + convert real drone datasets (VisDrone auto; others
               are picked up if you placed them under data/real/<name>)
  5. complete  teacher fills the classes each real dataset never labelled
  6. mix       build train list = synthetic + real (real oversampled);
               validation = REAL images only (honest score)
  7. final     train the final model on the mix, starting from the teacher
  8. export    ONNX (+ TensorRT engine if TensorRT is installed)
  9. mission   fly a simulated delivery using the trained model as the eyes
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
STAGES = ["gpu", "synth", "teacher", "real", "complete", "mix", "final", "export", "mission"]


def run(cmd: list, stage: str) -> None:
    cmd = [str(c) for c in cmd]
    print(f"\n[{stage}] $ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[{stage}] FAILED (exit {r.returncode}). Fix the error above, then re-run "
                 f"`python scripts/pipeline.py --from {stage}`.")
    print(f"[{stage}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def trained(weights: Path) -> bool:
    """A training run counts as finished only after Ultralytics' final validation
    (which writes confusion_matrix.png). best.pt alone is saved every epoch, so it
    would make an interrupted run look finished and skip the rest of its training."""
    run_dir = weights.parent.parent
    return weights.exists() and ((run_dir / "confusion_matrix.png").exists() or (run_dir / ".done").exists())


REAL_BASE = ROOT / "data" / "real"   # set per run mode in main(): data/real or data/real_quick


def real_sets() -> list[Path]:
    base = REAL_BASE
    return sorted(p for p in base.glob("*") if (p / "source.json").exists()) if base.exists() else []


def has_split(d: Path, split: str) -> bool:
    img = d / "images" / split
    return img.exists() and any(img.iterdir())


def is_completed(d: Path) -> bool:
    try:
        return bool(json.loads((d / "source.json").read_text()).get("completed"))
    except Exception:
        return False


def keep_awake() -> None:
    """Stop Windows from sleeping while the pipeline runs (released when it exits)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("[pipeline] Windows sleep blocked while training runs (screen may still turn off).")


def main() -> None:
    keep_awake()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small numbers for a fast end-to-end check")
    ap.add_argument("--from", dest="start", choices=STAGES, default=None, help="force re-run from this stage")
    ap.add_argument("--only", choices=STAGES, default=None, help="run a single stage")
    ap.add_argument("--model", default="yolo11s.pt", help="base model (yolo11n.pt is faster, yolo11s.pt more accurate)")
    ap.add_argument("--synth-count", type=int, default=None)
    ap.add_argument("--teacher-epochs", type=int, default=None)
    ap.add_argument("--final-epochs", type=int, default=None)
    ap.add_argument("--final-imgsz", type=int, default=960, help="bigger = better on tiny birds/people, slower")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0", help="GPU index (keep 0 on a single-GPU laptop)")
    ap.add_argument("--no-visdrone", action="store_true", help="skip the automatic VisDrone download")
    args = ap.parse_args()

    q = args.quick
    synth_count = args.synth_count or (600 if q else 8000)
    teacher_epochs = args.teacher_epochs or (5 if q else 60)
    final_epochs = args.final_epochs or (5 if q else 60)
    tag = "_quick" if q else ""

    synth_dir = ROOT / f"data/skymap{tag}"
    mix_dir = ROOT / f"data/mix{tag}"
    project = ROOT / "runs/dronemap"
    teacher_w = project / f"teacher{tag}" / "weights" / "best.pt"
    final_w = project / f"final{tag}" / "weights" / "best.pt"

    forced = set(STAGES[STAGES.index(args.start):]) if args.start else set()

    def want(stage: str, done: bool) -> bool:
        if args.only:
            return stage == args.only
        if stage in forced:
            return True
        if done:
            print(f"[{stage}] already done - skipping (use --from {stage} to redo)")
        return not done

    # 1. GPU ------------------------------------------------------------------
    if want("gpu", False):
        run([PY, "scripts/check_gpu.py"], "gpu")

    # 2. Synthetic ------------------------------------------------------------
    if want("synth", (synth_dir / "dataset.yaml").exists()):
        if synth_dir.exists() and "synth" in forced:
            shutil.rmtree(synth_dir)
        run([PY, "scripts/generate_dataset_v2.py", "--count", synth_count, "--out", synth_dir,
             "--workers", max(2, args.workers)], "synth")

    # 3. Teacher --------------------------------------------------------------
    if want("teacher", trained(teacher_w)):
        run([PY, "training/train.py", "--data", synth_dir / "dataset.yaml", "--model", args.model,
             "--epochs", teacher_epochs, "--imgsz", 640, "--project", project, "--name", f"teacher{tag}",
             "--workers", args.workers, "--cache", "ram" if q else "disk", "--patience", 20, "--device", args.device], "teacher")

    # 4. Real data ------------------------------------------------------------
    global REAL_BASE
    REAL_BASE = ROOT / "data" / ("real_quick" if q else "real")
    vd = REAL_BASE / "visdrone"
    splits = ["val"] if q else ["train", "val"]
    # Older versions put the quick run's val-only VisDrone in data/real; move it aside
    # so the full run downloads the full set and completes it with the full teacher.
    if not q and (vd / "source.json").exists() and not has_split(vd, "train"):
        dest = ROOT / "data" / "real_quick" / "visdrone"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(vd), str(dest))
        print("[real] moved the quick run's val-only VisDrone to data/real_quick; downloading the full set")
    real_ran = False
    if not args.no_visdrone and want("real", (vd / "source.json").exists() and all(has_split(vd, sp) for sp in splits)):
        real_ran = True
        run([PY, "scripts/ingest_real.py", "ingest", "visdrone", "--download", "--splits", *splits,
             "--out", vd], "real")
    sets = real_sets()
    if not args.only or args.only in ("real", "complete"):
        print(f"[real] real datasets found: {[p.name for p in sets] or 'none'}")

    # 5. Label completion -----------------------------------------------------
    todo = [d for d in sets if not is_completed(d)] if "complete" not in forced else sets
    if sets and want("complete", not todo):
        if not teacher_w.exists():
            sys.exit("[complete] teacher weights missing - run the teacher stage first.")
        real_ran = True
        run([PY, "scripts/complete_labels.py", "--real", *(todo or sets), "--teacher", teacher_w,
             "--imgsz", 960, "--batch", 8, "--device", args.device], "complete")

    # 6. Mix --------------------------------------------------------------------
    if real_ran and mix_dir.exists():
        shutil.rmtree(mix_dir)  # real data changed: rebuild the mix
    if want("mix", (mix_dir / "dataset.yaml").exists()):
        cmd = [PY, "scripts/build_mix.py", "--synthetic", synth_dir, "--out", mix_dir]
        if real_sets():
            cmd += ["--real", *real_sets(), "--real-weight", 3]
        run(cmd, "mix")

    # 7. Final ------------------------------------------------------------------
    if want("final", trained(final_w)):
        run([PY, "training/train.py", "--data", mix_dir / "dataset.yaml",
             "--model", teacher_w if teacher_w.exists() else args.model,
             "--epochs", final_epochs, "--imgsz", args.final_imgsz, "--project", project,
             "--name", f"final{tag}", "--workers", args.workers, "--cache", "False", "--patience", 20, "--device", args.device], "final")

    # 8. Export -----------------------------------------------------------------
    onnx = final_w.with_suffix(".onnx")
    if want("export", onnx.exists()):
        run([PY, "-c", f"from ultralytics import YOLO; YOLO(r'{final_w}').export(format='onnx', "
                       f"imgsz={args.final_imgsz}, simplify=True, half=False)"], "export")
        try:
            import tensorrt  # noqa: F401
            run([PY, "training/export_tensorrt.py", "--weights", final_w, "--imgsz", args.final_imgsz], "export")
        except ImportError:
            print("[export] TensorRT not installed - skipped .engine (ONNX on CUDA is fine on the laptop).")

    # 9. Mission ----------------------------------------------------------------
    if want("mission", False):
        out = ROOT / f"runs/missions/yolo{tag}"
        run([PY, "scripts/run_mission.py", "--perception", "yolo", "--weights", final_w,
             "--out", out, "--seed", 7], "mission")
        print(f"\nDONE. Open {out / 'mission.gif'} to watch the drone fly with its own eyes.")

    print("\nScores: open runs/dronemap/final*/results.png (mAP on REAL images = the honest number).")


if __name__ == "__main__":
    main()
