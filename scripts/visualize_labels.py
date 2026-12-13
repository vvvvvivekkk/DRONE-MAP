"""
Visualize YOLO labels overlaid on generated images.

Essential for debugging: if boxes don't line up with the content, the
projection math in the scene generator is wrong.

Usage:
    python scripts/visualize_labels.py --dir data/synthetic --out data/_viz
    python scripts/visualize_labels.py --dir data/synthetic --out data/_viz --limit 20
    python scripts/visualize_labels.py --dir data/synthetic --names training/dataset.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

try:
    import yaml
    from PIL import Image, ImageDraw, ImageFont
    from rich.logging import RichHandler
except ImportError as e:
    print(f"Missing dependency: {e}. Run `pip install -r requirements.txt`.", file=sys.stderr)
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[RichHandler(markup=True)])
logger = logging.getLogger("dronemap.viz")

# Per-class rendering style (BGR-ish RGB; readable on most scenes)
CLASS_STYLE = {
    0: {"name": "safe_landing", "color": (40, 220, 60),  "width": 3},
    1: {"name": "obstacle",     "color": (220, 60, 40),  "width": 2},
}


def load_class_names(names_yaml: Path | None) -> dict[int, str]:
    """If a dataset.yaml is given, pull class names from it; else use defaults."""
    if names_yaml is None or not names_yaml.exists():
        return {k: v["name"] for k, v in CLASS_STYLE.items()}
    with open(names_yaml) as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        return dict(enumerate(names))
    return {int(k): v for k, v in names.items()}


def read_yolo_labels(lbl: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not lbl.exists():
        return rows
    for line in lbl.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        xc, yc, w, h = (float(x) for x in parts[1:5])
        rows.append((cls, xc, yc, w, h))
    return rows


def draw_boxes(
    img: Image.Image,
    rows: list[tuple[int, float, float, float, float]],
    class_names: dict[int, str],
) -> Image.Image:
    overlay = img.copy().convert("RGB")
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    W, H = img.size
    for cls, xc, yc, w, h in rows:
        style = CLASS_STYLE.get(cls, {"color": (255, 255, 0), "width": 2})
        name = class_names.get(cls, f"cls_{cls}")
        x1 = (xc - w / 2) * W
        y1 = (yc - h / 2) * H
        x2 = (xc + w / 2) * W
        y2 = (yc + h / 2) * H
        draw.rectangle([x1, y1, x2, y2], outline=style["color"], width=style["width"])
        label = name
        if font:
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            draw.rectangle([x1, y1 - th - 2, x1 + tw + 4, y1], fill=style["color"])
            draw.text((x1 + 2, y1 - th - 1), label, fill=(0, 0, 0), font=font)
    return overlay


def side_by_side(original: Image.Image, overlay: Image.Image) -> Image.Image:
    W, H = original.size
    canvas = Image.new("RGB", (W * 2 + 10, H), (30, 30, 30))
    canvas.paste(original.convert("RGB"), (0, 0))
    canvas.paste(overlay, (W + 10, 0))
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description="Overlay YOLO labels on dataset images")
    p.add_argument("--dir", type=Path, required=True, help="Dataset dir (contains images/ and labels/)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for annotated images")
    p.add_argument("--names", type=Path, default=Path("training/dataset.yaml"),
                   help="Optional dataset.yaml for class names")
    p.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    p.add_argument("--side_by_side", action="store_true", default=True,
                   help="Original | annotated side-by-side (default)")
    args = p.parse_args()

    img_dir = args.dir / "images"
    lbl_dir = args.dir / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        logger.error(f"[red]{args.dir} does not look like a dataset (missing images/ or labels/).[/red]")
        sys.exit(2)
    args.out.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(args.names)
    logger.info(f"Classes: {class_names}")

    # Recurse so both flat (images/*.png) and split (images/train/*.png) layouts work.
    images = sorted(p for ext in ("*.png", "*.jpg") for p in img_dir.rglob(ext))
    if args.limit:
        images = images[: args.limit]

    for img_path in images:
        lbl = lbl_dir / img_path.relative_to(img_dir).with_suffix(".txt")
        rows = read_yolo_labels(lbl)
        img = Image.open(img_path).convert("RGB")
        overlay = draw_boxes(img, rows, class_names)
        out = side_by_side(img, overlay) if args.side_by_side else overlay
        out_path = args.out / f"{img_path.stem}_viz.png"
        out.save(out_path)
        logger.info(f"  {img_path.name}: {len(rows)} boxes -> {out_path.name}")

    logger.info(f"[green]Wrote {len(images)} visualizations to {args.out}[/green]")


if __name__ == "__main__":
    main()
