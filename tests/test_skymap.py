"""Tests for the SkyMap core: classes, world, renderer, occupancy, planner, decoder, datasets."""

from __future__ import annotations

import numpy as np
import pytest

from skymap.classes import CLASSES, NUM_CLASSES
from inference.schemas import CLASS_ORDER


# --------------------------------------------------------------------- classes
def test_api_classes_match_skymap() -> None:
    """YOLO class ids must mean the same thing in training and inference."""
    assert [c.value for c in CLASS_ORDER] == CLASSES
    assert NUM_CLASSES == 9


def test_training_yaml_matches_classes() -> None:
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).parent.parent / "training" / "dataset.yaml").read_text())
    assert [cfg["names"][i] for i in range(len(cfg["names"]))] == CLASSES


# ----------------------------------------------------------------------- world
@pytest.fixture(scope="module")
def world():
    from skymap.world import build_world
    from pathlib import Path
    import yaml
    cfg = yaml.safe_load((Path(__file__).parent.parent / "config" / "scene_config.yaml").read_text())
    return build_world(cfg, size=160, seed=3)


def test_world_has_core_classes(world) -> None:
    present = {o.cls for o in world.objects}
    for cls in ("building", "tree", "vehicle", "person"):
        assert cls in present
    assert len(world.safe_zones) > 0


def test_world_step_moves_airborne(world) -> None:
    movers = [o for o in world.objects if o.cls in ("bird", "drone")]
    if not movers:
        pytest.skip("no airborne agents in this seed")
    before = [tuple(o.center) for o in movers]
    world.step(1.0)
    after = [tuple(o.center) for o in movers]
    assert before != after


# -------------------------------------------------------------------- renderer
def test_nadir_render_labels_are_valid(world) -> None:
    from skymap.camera import Camera
    from skymap.render import Renderer
    z = world.safe_zones[0]
    cam = Camera(x=z.cx, y=z.cy, z=z.z + 40, yaw=0.0, pitch=-90.0, width=320, height=320, hfov_deg=70)
    res = Renderer().render(world, cam, np.random.default_rng(0))
    assert res.image.size == (320, 320)
    assert res.labels, "nadir view over a safe zone should produce labels"
    for cls, cx, cy, w, h in res.labels:
        assert 0 <= cls < NUM_CLASSES
        assert 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1


# ------------------------------------------------------------ occupancy/planner
def test_planner_finds_collision_free_path(world) -> None:
    from skymap.occupancy import build_occupancy
    from skymap.planner import plan_path, path_blocked
    om = build_occupancy(world, res=2.0)
    s = world.safe_zones[0]
    g = world.safe_zones[-1]
    res = plan_path(om, (s.cx, s.cy, s.z + 15), (g.cx, g.cy, g.z + 15), cruise_alt_m=35)
    assert res.ok, res.reason
    assert len(res.waypoints) >= 2
    assert path_blocked(om, res.waypoints) is None


def test_occupancy_blocks_buildings(world) -> None:
    from skymap.occupancy import build_occupancy
    om = build_occupancy(world, res=2.0)
    b = next(o for o in world.objects if o.cls == "building")
    cx, cy = b.center[0], b.center[1]
    assert om.blocked_world(cx, cy, 1.0)


# --------------------------------------------------------------------- decoder
class _FakeRT:
    """Use DroneMapRuntime.decode without loading an ONNX model."""
    from inference.runtime import DroneMapRuntime
    decode = DroneMapRuntime.decode


def test_decoder_raw_layout_with_letterbox() -> None:
    nc = NUM_CLASSES
    raw = np.zeros((1, 4 + nc, 3), dtype=np.float32)
    # Two overlapping 'person' boxes (NMS should keep one) + one 'drone'.
    raw[0, :4, 0] = [320, 320, 64, 64]; raw[0, 4 + 0, 0] = 0.9
    raw[0, :4, 1] = [322, 321, 64, 64]; raw[0, 4 + 0, 1] = 0.8
    raw[0, :4, 2] = [100, 200, 20, 20]; raw[0, 4 + 3, 2] = 0.7
    # 640x480 image letterboxed into 640: scale 1, pad_y 80.
    dets = _FakeRT().decode(raw, 0.25, 0.5, 1.0, (0, 80), (640, 480))
    assert sorted(d.cls.value for d in dets) == ["drone", "person"]
    person = next(d for d in dets if d.cls.value == "person")
    assert abs(person.bbox.y_center - (320 - 80) / 480) < 1e-3
    assert person.range_m is not None and person.range_m > 0


def test_decoder_nms_layout() -> None:
    raw = np.array([[[10, 10, 50, 50, 0.9, 2], [0, 0, 5, 5, 0.1, 1]]], dtype=np.float32)
    dets = _FakeRT().decode(raw, 0.25, 0.5, 1.0, (0, 0), (640, 640))
    assert len(dets) == 1 and dets[0].cls.value == "bird"


# -------------------------------------------------------------------- datasets
def test_mask_to_boxes_and_split() -> None:
    from skymap.datasets.common import mask_to_boxes, split_for
    m = np.zeros((100, 100), np.uint8)
    m[10:30, 10:40] = 1
    m[60:90, 60:70] = 1
    boxes = mask_to_boxes(m, min_area_px=20)
    assert len(boxes) == 2
    assert split_for("seq_a", 0.2) == split_for("seq_a", 0.2)  # deterministic


def test_registry_classes_are_known() -> None:
    from skymap.datasets.registry import DATASETS
    for name, d in DATASETS.items():
        for c in d.covered:
            assert c in CLASSES, f"{name}: unknown class {c}"
