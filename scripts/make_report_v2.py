"""Collect every v2 result into runs/v2/report.json and a readable runs/v2/report.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["person", "vehicle", "bird", "drone", "power_line"]
NAMES = {"abl_synth": "Synthetic only", "abl_real": "Real only (VisDrone)",
         "abl_mix_raw": "Synthetic + Real (no teacher)", "abl_mix_teacher": "Synthetic + Real + teacher (ours)",
         "v1_final": "v1 model (Review 1)", "v2_final": "v2 model (all real sets)"}


def jl(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    sfx = a.suffix
    rep = {"detection": {}, "tiled": None, "tracking": {}, "speed": None, "missions": None}
    md = ["# SkyMap v2 results", "",
          "All detection scores are AP50 against **human labels only** (teacher labels never used for scoring).", ""]

    md += ["## Detection (AP50 on real test photos)", "",
           "| Model | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
    for key in ["abl_synth", "abl_real", "abl_mix_raw", "abl_mix_teacher", "v1_final", "v2_final"]:
        tag = key if key == "v1_final" else key + sfx
        r = jl(ROOT / "runs" / "eval_fair" / f"{tag}.json")
        if not r:
            continue
        rep["detection"][tag] = r
        pc = r.get("per_class_ap50", {})
        md.append(f"| {NAMES[key]} | " + " | ".join(f"{pc[c]:.2f}" if c in pc else "–" for c in ORDER) + " |")
    md += ["", "Test sets: people/vehicles = VisDrone val (548 photos) + VisDrone-MOT video (2,846 frames); "
           "drones = DUT Anti-UAV test + AOT test; birds = AOT test; power lines = TTPLA test.", ""]

    t = jl(ROOT / "runs" / "eval_tiled" / f"v2_final{sfx}.json")
    if t:
        rep["tiled"] = t
        md += ["## Tiny objects: normal vs tiled inference (v2)", "", "| Test set | Class | Normal | Tiled |",
               "|---|---|---|---|"]
        for s, v in t["sources"].items():
            for c, x in v["classes"].items():
                md.append(f"| {s} | {c} | {x['normal_ap50']:.2f} | {x['tiled_ap50']:.2f} |")
            md.append(f"| {s} | time per frame | {v['ms_normal']} ms | {v['ms_tiled']} ms |")
        md.append("")

    md += ["## Tracking on real drone video (VisDrone-MOT)", "", "| Model | MOTA | IDF1 | ID switches | FPS |",
           "|---|---|---|---|---|"]
    for tag in ["v1_final", f"v2_final{sfx}"]:
        r = jl(ROOT / "runs" / "eval_tracking" / f"{tag}.json")
        if r:
            rep["tracking"][tag] = r
            md.append(f"| {tag} | {r['MOTA']:.3f} | {r['IDF1']:.3f} | {r['ID_switches']} | {r['mean_fps']} |")
    md.append("")

    s = jl(ROOT / "runs" / "speed" / f"v2_final{sfx}.json")
    if s:
        rep["speed"] = s
        md += [f"## Speed on {s['device']}", "", "| Format | Size | ms/frame | FPS |", "|---|---|---|---|"]
        md += [f"| {r['format']} | {r['imgsz']} | {r['ms']} | {r['fps']} |" for r in s["results"]]
        md.append("")

    m = jl(ROOT / "runs" / "missions" / f"eval{sfx}" / "summary.json")
    if m:
        rep["missions"] = m
        md += ["## Flight tests (different simulated cities)", "",
               "| Mode | Missions | Success | With collision | Near misses (<3 m) | Median closest (m) | Worst (m) | Re-plans |",
               "|---|---|---|---|---|---|---|---|"]
        for k, v in m.items():
            md.append(f"| {k} | {v['missions']} | {v['success_rate']:.0%} | {v['missions_with_collision']} | "
                      f"{v['near_misses_lt_3m']} | {v['median_min_sep_m']} | {v['worst_min_sep_m']} | {v['mean_replans']} |")
        md.append("")

    out = ROOT / "runs" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
