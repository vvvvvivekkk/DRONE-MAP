"""Tests for the dataset CLI without actually invoking Blender."""

from pathlib import Path

from scripts.generate_dataset import _completed_indices, _load_config


def test_completed_indices_empty(tmp_path: Path) -> None:
    assert _completed_indices(tmp_path) == set()


def test_completed_indices_detects_pairs(tmp_path: Path) -> None:
    img = tmp_path / "images"
    lbl = tmp_path / "labels"
    img.mkdir()
    lbl.mkdir()
    # Image + label pair = done
    (img / "urban_000000.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (lbl / "urban_000000.txt").write_text("")
    # Image only = not done
    (img / "urban_000001.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert _completed_indices(tmp_path) == {0}


def test_load_config_validates_shipped_yaml() -> None:
    cfg = _load_config(Path("config/scene_config.yaml"))
    assert cfg.area.size_meters > 0
    assert cfg.buildings.count_max >= cfg.buildings.count_min
    assert cfg.camera.image_width > 0
