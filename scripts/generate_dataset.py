"""
Production dataset generation CLI.

Wraps the Blender scene generator with orchestration: config validation,
batching, resumability, progress tracking, and structured logging.

Usage:
    python scripts/generate_dataset.py generate --count 10000 --out data/v0.1 --workers 2
    python scripts/generate_dataset.py validate --config config/scene_config.yaml
    python scripts/generate_dataset.py stats --dir data/v0.1
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

try:
    import typer
    import yaml
    from pydantic import BaseModel, Field, ValidationError
    from rich.console import Console
    from rich.logging import RichHandler
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
except ImportError as e:
    print(
        "Missing dependency: install with `pip install -r requirements.txt`.\n"
        f"Error: {e}",
        file=sys.stderr,
    )
    sys.exit(1)

# ----- Logging -------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
logger = logging.getLogger("dronemap.dataset")
console = Console()

app = typer.Typer(
    name="dronemap-dataset",
    help="Production dataset generation for drone-map perception models.",
    no_args_is_help=True,
    add_completion=False,
)


# ----- Scene config schema (for validation) --------------------------
class _AreaCfg(BaseModel):
    size_meters: float = Field(gt=0)
    ground_rgb: list[float]


class _BuildingsCfg(BaseModel):
    count_min: int = Field(ge=1)
    count_max: int = Field(ge=1)
    footprint_m_min: float = Field(gt=0)
    footprint_m_max: float = Field(gt=0)
    height_m_min: float = Field(gt=0)
    height_m_max: float = Field(gt=0)
    wall_color_rgb_options: list[list[float]]
    min_gap_m: float = Field(gt=0)


class _CameraCfg(BaseModel):
    altitude_m_min: float = Field(gt=0)
    altitude_m_max: float = Field(gt=0)
    tilt_deg_min: float
    tilt_deg_max: float
    fov_degrees: float = Field(gt=0, lt=180)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


class _RenderCfg(BaseModel):
    samples: int = Field(ge=1)


class SceneConfig(BaseModel):
    area: _AreaCfg
    buildings: _BuildingsCfg
    camera: _CameraCfg
    render: _RenderCfg

    class Config:
        extra = "allow"  # allow unknown keys (rooftop_obstacles, lighting, etc.)


def _load_config(path: Path) -> SceneConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    try:
        return SceneConfig(**raw)
    except ValidationError as e:
        logger.error(f"[red]Config invalid:[/red]\n{e}")
        raise typer.Exit(code=2)


# ----- Resumability helpers ------------------------------------------
def _completed_indices(out_dir: Path) -> set[int]:
    """Return indices of images already rendered (both PNG and label must exist)."""
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return set()
    done = set()
    for p in img_dir.glob("urban_*.png"):
        try:
            idx = int(p.stem.split("_")[1])
        except (ValueError, IndexError):
            continue
        if (lbl_dir / f"{p.stem}.txt").exists():
            done.add(idx)
    return done


def _run_blender_batch(
    start_idx: int,
    count: int,
    out_dir: Path,
    config: Path,
    blender_bin: str,
    script: Path,
) -> int:
    """Invoke headless Blender for a single batch. Returns exit code."""
    cmd = [
        blender_bin,
        "--background",
        "--python", str(script),
        "--",
        "--count", str(count),
        "--out", str(out_dir),
        "--config", str(config),
        "--start_idx", str(start_idx),
    ]
    logger.info(f"[cyan]$ {' '.join(cmd)}[/cyan]")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


# ----- Commands ------------------------------------------------------
@app.command("validate")
def validate_cmd(
    config: Path = typer.Option("config/scene_config.yaml", exists=True, readable=True),
) -> None:
    """Validate a scene config against the schema."""
    cfg = _load_config(config)
    logger.info(f"[green]OK[/green] — config `{config}` validates.")
    logger.info(
        f"  area {cfg.area.size_meters}m²  "
        f"buildings {cfg.buildings.count_min}-{cfg.buildings.count_max}  "
        f"altitude {cfg.camera.altitude_m_min}-{cfg.camera.altitude_m_max}m  "
        f"samples {cfg.render.samples}"
    )


@app.command("generate")
def generate_cmd(
    count: int = typer.Option(..., help="Total number of images to produce."),
    out: Path = typer.Option(..., help="Output directory (created if missing)."),
    config: Path = typer.Option("config/scene_config.yaml"),
    batch_size: int = typer.Option(200, help="Images per Blender process."),
    blender_bin: str = typer.Option("blender", help="Blender executable."),
    resume: bool = typer.Option(True, help="Skip indices already done."),
) -> None:
    """Generate a labeled synthetic dataset in resumable batches."""
    cfg = _load_config(config)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)

    script = Path("blender_scripts/generate_scene.py").resolve()
    if not script.exists():
        logger.error(f"Scene script not found: {script}")
        raise typer.Exit(code=1)

    done = _completed_indices(out) if resume else set()
    todo = [i for i in range(count) if i not in done]
    if not todo:
        logger.info("[green]Nothing to do — all images present.[/green]")
        return

    logger.info(
        f"Target: {count} images. Already done: {len(done)}. "
        f"To render: {len(todo)} in batches of {batch_size}."
    )

    # Write a run manifest for traceability
    manifest = {
        "count_target": count,
        "batch_size": batch_size,
        "config_path": str(config),
        "config_snapshot": cfg.model_dump(mode="json"),
        "blender_bin": blender_bin,
    }
    with open(out / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # Batch the todo list by contiguous ranges
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Rendering...", total=len(todo))
        i = 0
        while i < len(todo):
            # Pick a contiguous run from todo
            start = todo[i]
            run_len = 1
            while (
                i + run_len < len(todo)
                and todo[i + run_len] == start + run_len
                and run_len < batch_size
            ):
                run_len += 1

            code = _run_blender_batch(
                start_idx=start,
                count=run_len,
                out_dir=out,
                config=config,
                blender_bin=blender_bin,
                script=script,
            )
            if code != 0:
                logger.error(
                    f"[red]Blender exited with code {code} on batch "
                    f"[{start}, {start + run_len}). Rerun to resume.[/red]"
                )
                raise typer.Exit(code=code)

            progress.advance(task, run_len)
            i += run_len

    logger.info(f"[green]Done.[/green] Dataset at {out}")


@app.command("stats")
def stats_cmd(
    dir: Path = typer.Option(..., exists=True, file_okay=False),
) -> None:
    """Summarize a generated dataset."""
    img_dir = dir / "images"
    lbl_dir = dir / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        logger.error(f"{dir} doesn't look like a dataset (missing images/ or labels/).")
        raise typer.Exit(code=1)

    n_images = sum(1 for _ in img_dir.glob("*.png"))
    n_labels = sum(1 for _ in lbl_dir.glob("*.txt"))
    class_counts: dict[int, int] = {}
    boxes_per_image: list[int] = []
    for lp in lbl_dir.glob("*.txt"):
        with open(lp) as f:
            n_boxes = 0
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls = int(parts[0])
                class_counts[cls] = class_counts.get(cls, 0) + 1
                n_boxes += 1
            boxes_per_image.append(n_boxes)
    avg_boxes = sum(boxes_per_image) / len(boxes_per_image) if boxes_per_image else 0

    logger.info(f"[bold]Dataset at {dir}[/bold]")
    logger.info(f"  images:  {n_images}")
    logger.info(f"  labels:  {n_labels}")
    logger.info(f"  avg boxes/image: {avg_boxes:.1f}")
    for cls, cnt in sorted(class_counts.items()):
        name = {0: "safe_landing", 1: "obstacle"}.get(cls, f"class_{cls}")
        logger.info(f"  class {cls} ({name}): {cnt} instances")


if __name__ == "__main__":
    app()
