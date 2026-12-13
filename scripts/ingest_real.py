"""
Ingest real drone-view datasets into SkyMap's 9-class YOLO format.

    python scripts/ingest_real.py list
    python scripts/ingest_real.py info semantic_drone
    python scripts/ingest_real.py ingest visdrone --download --out data/real/visdrone
    python scripts/ingest_real.py ingest semantic_drone --src D:/datasets/semantic_drone --out data/real/semantic_drone
    python scripts/ingest_real.py ingest own_video --src D:/videos/tello --out data/real/own

Each output folder gets images/{train,val}, labels/{train,val}, dataset.yaml
and source.json (which classes are covered — needed by complete_labels.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skymap.datasets import DATASETS  # noqa: E402
from skymap.datasets.common import Writer  # noqa: E402


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest}")
        return dest
    print(f"  downloading {url}")

    def hook(n, bs, total):
        if total > 0 and n % 200 == 0:
            print(f"    {min(100, n * bs * 100 // total)}%", end="\r", flush=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(dest)
    print()
    return dest


def _unzip(zp: Path, to: Path) -> None:
    marker = to / f".unzipped_{zp.stem}"
    if marker.exists():
        return
    print(f"  extracting {zp.name}")
    with zipfile.ZipFile(zp) as z:
        z.extractall(to)
    marker.write_text("ok")


def cmd_list(_args) -> None:
    print(f"{'name':16s} {'covers':48s} view")
    for k, s in DATASETS.items():
        auto = " [auto-download]" if s.download_url else ""
        print(f"{k:16s} {', '.join(s.covered) or '(unlabeled)':48s} {s.view}{auto}")


def cmd_info(args) -> None:
    s = DATASETS[args.name]
    print(json.dumps({"name": s.name, "title": s.title, "view": s.view, "covered": s.covered,
                      "license": s.license, "homepage": s.homepage, "how_to_get": s.manual}, indent=2))


def cmd_ingest(args) -> None:
    spec = DATASETS[args.name]
    out = Path(args.out or f"data/real/{args.name}")
    opts = dict(spec.defaults)
    if args.every_n:
        opts["every_n"] = args.every_n
    if args.val_frac is not None:
        opts["val_frac"] = args.val_frac

    writer = Writer(out, spec.title, spec.covered, spec.license, spec.homepage, max_side=args.max_side)
    sources: list[tuple[Path, dict]] = []
    if args.download:
        if not spec.download_url:
            raise SystemExit(f"{args.name} has no scripted download. How to get it:\n  {spec.manual}")
        cache = Path(args.cache)
        for split in args.splits:
            url = spec.download_url.format(split=split)
            zp = _download(url, cache / Path(url).name)
            _unzip(zp, cache)
            folder = cache / Path(url).stem
            sources.append((folder, {"split": "val" if split == "val" else "train"}))
    else:
        if not args.src:
            raise SystemExit(f"--src required (or --download if supported). How to get {args.name}:\n  {spec.manual}")
        for s in args.src:
            sources.append((Path(s), {}))

    for folder, extra in sources:
        if not folder.exists():
            raise SystemExit(f"Not found: {folder}")
        print(f"[ingest] {spec.title}: {folder}")
        spec.convert(folder, writer, **{**opts, **extra})

    m = writer.finish({"sources": [str(f) for f, _ in sources]})
    print(f"[ingest] done -> {out}")
    print(f"  images: {m['images']}")
    print(f"  covered: {m['covered']}   (uncovered classes get teacher labels in complete_labels.py)")
    for k, v in sorted(m["instances"].items()):
        print(f"    {k:16s} {v}")


def main() -> None:
    p = argparse.ArgumentParser(description="Real drone dataset ingestion")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    pi = sub.add_parser("info")
    pi.add_argument("name", choices=list(DATASETS))
    pg = sub.add_parser("ingest")
    pg.add_argument("name", choices=list(DATASETS))
    pg.add_argument("--src", nargs="*", help="Local dataset folder(s)")
    pg.add_argument("--download", action="store_true", help="Download automatically (where supported)")
    pg.add_argument("--splits", nargs="*", default=["train", "val"])
    pg.add_argument("--cache", default="data/_downloads")
    pg.add_argument("--out", default=None)
    pg.add_argument("--every-n", type=int, default=None, help="Video datasets: keep every Nth frame")
    pg.add_argument("--val-frac", type=float, default=None)
    pg.add_argument("--max-side", type=int, default=1280)
    args = p.parse_args()
    {"list": cmd_list, "info": cmd_info, "ingest": cmd_ingest}[args.cmd](args)


if __name__ == "__main__":
    main()
