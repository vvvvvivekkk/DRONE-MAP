import numpy as np

from skymap.tiled import ap50, nms, _tiles
from skymap.tracking import HazardTracker


def test_tracker_estimates_velocity():
    tr = HazardTracker()
    cam = np.zeros(3)
    for k in range(6):
        t = k * 0.5
        dets = [{"cls": "bird", "pos": np.array([20.0 + 8.0 * t, 5.0, 30.0])}]
        tr.update(dets, t, cam)
    d = dets[0]
    assert d["tid"] == 1 and tr.n_tracks == 1
    assert d["vel"] is not None and abs(d["vel"][0] - 8.0) < 2.0 and abs(d["vel"][1]) < 1.0


def test_tracker_keeps_classes_apart_and_drops_old():
    tr = HazardTracker(max_age_s=1.0)
    tr.update([{"cls": "bird", "pos": np.array([0.0, 0, 30])}, {"cls": "drone", "pos": np.array([1.0, 0, 30])}], 0.0)
    assert tr.n_tracks == 2
    tr.update([], 2.0)
    assert tr.n_tracks == 0


def test_tiles_cover_image():
    t = _tiles(1920, 1080, 640, 0.2)
    xs = {x for x, _ in t}; ys = {y for _, y in t}
    assert min(xs) == 0 and max(xs) + 640 >= 1920 and min(ys) == 0 and max(ys) + 640 >= 1080


def test_nms_and_ap50():
    b = np.array([[0, 0, 10, 10, .9, 2], [1, 1, 10, 10, .8, 2], [50, 50, 60, 60, .7, 2]], float)
    assert len(nms(b, 0.5)) == 2
    gt = [np.array([[2, 0, 0, 10, 10], [2, 50, 50, 60, 60]], float)]
    assert abs(ap50([nms(b)], gt, 2) - 1.0) < 1e-6
    assert ap50([np.zeros((0, 6))], gt, 2) == 0.0
