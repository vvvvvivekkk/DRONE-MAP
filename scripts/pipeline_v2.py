"""
SkyMap v2: real human-labelled data for every hazard class, fair scores,
the comparison table, tracking, speed and 20-city flight tests.

    python scripts/pipeline_v2.py                 # everything, resumes where it stopped
    python scripts/pipeline_v2.py --skip-ablations
    python scripts/pipeline_v2.py --only eval     # one stage
    python scripts/pipeline_v2.py --quick         # tiny numbers: checks the whole chain in minutes

Stages (each is skipped when its result already exists):
  check      data present? builds visdrone_raw (VisDrone with ONLY human labels)
  complete   teacher fills missing classes in the TRAIN split of the new real sets
             (val/test stay human-labelled: that is what makes the scores fair)
  abl_*      comparison table, same recipe for each (640 px, from COCO weights):
               abl_synth        synthetic only
               abl_real         real only (VisDrone, human labels)
               abl_mix_raw      synthetic + real, no teacher labels
               abl_mix_teacher  synthetic + real + teacher labels  (our method)
  v2         final model: synthetic + VisDrone + DUT Anti-UAV + AOT + TTPLA,
             fine-tuned from the v1 model, 800 px
  eval       fair scores (human labels only) for v1, v2 and every ablation
  tiled      tiled inference for tiny birds/drones (v2)
  track      ByteTrack on real drone video, MOTA / IDF1 (v2)
  speed      ms per frame, FPS, TensorRT FP16 if it installs (v2)
  missions   20 cities x {oracle, full system, no tracker, no re-planning}
  report     one summary: runs/v2/report.json + report.md
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = sys.executable

from skymap.classes import CLASSES  # noqa: E402

STAGES = ["check", "complete", "abl_synth", "abl_real", "abl_mix_raw", "abl_mix_teacher",
          "v2", "eval", "tiled", "track", "speed", "missions", "report"]
ABLATIONS = ["abl_synth", "abl_real", "abl_mix_raw", "abl_mix_teacher"]
REAL = ROOT / "data" / "real"
PROJECT = ROOT / "runs" / "dronemap"
NEW_SETS = ["dut_antiuav", "aot", "ttpla"]
TEST_SETS = ["visdrone_test", "visdrone_mot", "dut_antiuav", "aot", "ttpla"]


def log(msg: str) -> None:
    line = f"[v2 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "v2_status.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list, stage: str) -> None:
    cmd = [str(c) for c in cmd]
    log(f"{stage}: $ {' '.join(cmd)}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[{stage}] FAILED (exit {r.returncode}). Fix the error above, then run start_v2.bat again "
                 f"(it continues from this stage).")
    log(f"{stage}: done in {(time.time() - t0) / 60:.1f} min")


def trained(name: str) -> bool:
    d = PROJECT / name
    return (d / "weights" / "best.pt").exists() and ((d / "confusion_matrix.png").exists() or (d / ".done").exists())


def weights(name: str) -> Path:
    return PROJECT / name / "weights" / "best.pt"


def keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def imgs(d: Path, split: str) -> list[str]:
    p = d / "images" / split
    return [x.resolve().as_posix() for x in sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))] if p.is_dir() else []


def write_mix(name: str, train_parts: list[tuple[Path, str, int]], val_dirs: list[Path], limit: int = 0) -> Path:
    """train_parts: (dataset dir, split, repeat). val: human-labelled val splits only."""
    out = ROOT / "data" / "mix_v2" / name
    out.mkdir(parents=True, exist_ok=True)
    train, val, info = [], [], {}
    for d, split, rep in train_parts:
        t = imgs(d, split)
        if limit:
            t = t[:limit]
        train += t * rep
        info[d.name] = {"images": len(t), "repeat": rep}
    for d in val_dirs:
        v = imgs(d, "val")
        if limit:
            v = v[:max(20, limit // 4)]
        val += v
    (out / "train.txt").write_text("\n".join(train) + "\n")
    (out / "val.txt").write_text("\n".join(val) + "\n")
    (out / "dataset.yaml").write_text(
        f"# {name}: built by pipeline_v2.py (val = human labels only)\npath: {out.as_posix()}\n"
        "train: train.txt\nval: val.txt\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (out / "mix.json").write_text(json.dumps({"train": info, "train_images": len(train), "val_images": len(val),
                                              "val_sets": [d.name for d in val_dirs]}, indent=2))
    log(f"mix {name}: {len(train)} train images (with repeats), {len(val)} val images")
    return out / "dataset.yaml"


def link_tree(src: Path, dst: Path) -> None:
    """Hard-link images (no extra disk) — copy if the filesystem refuses."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        t = dst / f.name
        if t.exists():
            continue
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)


def unpack_incoming() -> None:
    """Datasets prepared in the cloud arrive as data/_incoming/*.zip: unpack into data/real."""
    import zipfile
    inc = ROOT / "data" / "_incoming"
    zips = sorted(inc.glob("*.zip")) if inc.exists() else []
    if not zips:
        return
    log(f"unpacking {len(zips)} dataset zips into data/real")
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(REAL)
        z.unlink()
    log("unpacked")


def make_visdrone_raw() -> Path:
    vd, raw = REAL / "visdrone", REAL / "visdrone_raw"
    orig = vd / "labels_orig" if (vd / "labels_orig").exists() else vd / "labels"
    if not any((vd / "images" / "train").glob("*.jpg")):
        sys.exit("[check] data/real/visdrone has no train photos. Run start_training.bat once (v1) first.")
    if (raw / "source.json").exists() and any((raw / "images" / "train").glob("*.jpg")):
        return raw
    log("building visdrone_raw: VisDrone train photos with ONLY the human labels")
    for split in ("train",):
        link_tree(vd / "images" / split, raw / "images" / split)
        (raw / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in (orig / split).glob("*.txt"):
            shutil.copy2(f, raw / "labels" / split / f.name)
    meta = json.loads((vd / "source.json").read_text())
    meta.update({"name": "VisDrone2019-DET train (human labels only)", "completed": False})
    meta.pop("completion", None)
    (raw / "source.json").write_text(json.dumps(meta, indent=2))
    return raw


def main() -> None:
    keep_awake()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--abl-epochs", type=int, default=15)
    ap.add_argument("--abl-imgsz", type=int, default=640)
    ap.add_argument("--v2-epochs", type=int, default=20)
    ap.add_argument("--v2-imgsz", type=int, default=800)
    ap.add_argument("--mission-seeds", type=int, default=20)
    a = ap.parse_args()

    q = a.quick
    lim = 64 if q else 0
    abl_ep, v2_ep = (1, 1) if q else (a.abl_epochs, a.v2_epochs)
    abl_sz, v2_sz = (320, 320) if q else (a.abl_imgsz, a.v2_imgsz)
    sfx = "_q" if q else ""
    forced = set(STAGES[STAGES.index(a.start):]) if a.start else set()

    def want(stage: str, done: bool) -> bool:
        if a.only:
            return stage == a.only
        if a.skip_ablations and stage in ABLATIONS:
            return False
        if stage in forced:
            return True
        if done:
            log(f"{stage}: already done - skipping")
        return not done

    synth = ROOT / "data" / "skymap"
    teacher = weights("teacher")
    v1 = weights("final")

    # ---------------------------------------------------------------- check
    unpack_incoming()
    need = [synth / "dataset.yaml", REAL / "visdrone" / "source.json", teacher, v1] + \
           [REAL / n / "source.json" for n in NEW_SETS + ["visdrone_test", "visdrone_mot", "visdrone_devval"]]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        sys.exit("[check] missing:\n  " + "\n  ".join(missing))
    raw = make_visdrone_raw()
    vd, dev = REAL / "visdrone", REAL / "visdrone_devval"
    if want("check", False):
        for n in NEW_SETS + ["visdrone_test", "visdrone_mot", "visdrone_devval"]:
            m = json.loads((REAL / n / "source.json").read_text())
            log(f"check: {n:16s} images {m['images']}  covers {m['covered']}")

    # ---------------------------------------------------------------- complete (train only)
    todo = [REAL / n for n in NEW_SETS
            if not json.loads((REAL / n / "source.json").read_text()).get("completed")]
    if want("complete", not todo):
        run([PY, "scripts/complete_labels.py", "--real", *(todo or [REAL / n for n in NEW_SETS]),
             "--teacher", teacher, "--splits", "train", "--imgsz", 960, "--batch", 8, "--device", a.device],
            "complete")

    def train(name: str, data: Path, model, epochs: int, imgsz: int, stage: str) -> None:
        run([PY, "training/train.py", "--data", data, "--model", model, "--epochs", epochs, "--imgsz", imgsz,
             "--project", PROJECT, "--name", name, "--workers", a.workers, "--cache", "False",
             "--patience", 100, "--device", a.device], stage)

    # ---------------------------------------------------------------- ablations
    abl = {
        "abl_synth": [(synth, "train", 1)],
        "abl_real": [(raw, "train", 1)],
        "abl_mix_raw": [(synth, "train", 1), (raw, "train", 1)],
        "abl_mix_teacher": [(synth, "train", 1), (vd, "train", 1)],
    }
    for stage, parts in abl.items():
        name = stage + sfx
        if want(stage, trained(name)):
            yml = write_mix(name, parts, [dev], lim)
            train(name, yml, "yolo11s.pt", abl_ep, abl_sz, stage)

    # ---------------------------------------------------------------- v2
    v2name = "v2_final" + sfx
    if want("v2", trained(v2name)):
        parts = [(synth, "train", 1), (vd, "train", 2), (REAL / "dut_antiuav", "train", 1),
                 (REAL / "aot", "train", 3), (REAL / "ttpla", "train", 3)]
        vals = [dev, REAL / "dut_antiuav", REAL / "aot", REAL / "ttpla"]
        yml = write_mix(v2name, parts, vals, lim)
        train(v2name, yml, v1, v2_ep, v2_sz, "v2")
    v2w = weights(v2name)

    # ---------------------------------------------------------------- evaluation
    models = {"v1_final": v1, v2name: v2w, **{s + sfx: weights(s + sfx) for s in ABLATIONS}}
    ev_dir = ROOT / "runs" / "eval_fair"
    for tag, w in models.items():
        out = ev_dir / f"{tag}.json"
        if w.exists() and want("eval", out.exists()):
            run([PY, "scripts/eval_fair.py", "--weights", w, "--device", a.device, "--imgsz",
                 v2_sz if tag in (v2name, "v1_final") else abl_sz, "--out", out,
                 *(["--max-images", 40] if q else [])], "eval")

    if v2w.exists():
        out = ROOT / "runs" / "eval_tiled" / f"{v2name}.json"
        if want("tiled", out.exists()):
            run([PY, "scripts/eval_tiled.py", "--weights", v2w, "--device", a.device, "--imgsz", v2_sz,
                 "--out", out, "--max-images", 20 if q else 400], "tiled")
        for tag, w in (("v1_final", v1), (v2name, v2w)):
            out = ROOT / "runs" / "eval_tracking" / f"{tag}.json"
            if want("track", out.exists()):
                run([PY, "scripts/eval_tracking.py", "--weights", w, "--device", a.device, "--out", out,
                     *(["--max-frames", 15] if q else [])], "track")
        out = ROOT / "runs" / "speed" / f"{v2name}.json"
        if want("speed", out.exists()):
            run([PY, "scripts/benchmark_speed.py", "--weights", v2w, "--device", a.device, "--out", out,
                 *(["--n", 5, "--no-trt", "--sizes", 320] if q else [])], "speed")
        mdir = ROOT / "runs" / "missions" / ("eval" + sfx)
        if want("missions", (mdir / "summary.json").exists() and
                len(json.loads((mdir / "summary.json").read_text())) >= 4):
            run([PY, "scripts/eval_missions.py", "--weights", v2w, "--seeds", 2 if q else a.mission_seeds,
                 "--out", mdir], "missions")

    # ---------------------------------------------------------------- report
    if want("report", False):
        run([PY, "scripts/make_report_v2.py", "--suffix", sfx], "report")
    log("ALL DONE. Results: runs/v2/report.md")


if __name__ == "__main__":
    main()
