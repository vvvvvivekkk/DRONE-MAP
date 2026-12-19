"""
Tiled ("sliced") inference for tiny objects.

A distant bird may be 4 pixels wide. Shrinking a 1920x1080 frame to 800 px
for the model makes it ~2 px: invisible. Tiled inference runs the model on
the whole frame AND on overlapping full-resolution tiles, then merges all
boxes with class-wise NMS. Costs about (tiles + 1)x the compute, so the
drone would run it only on the forward sky region or when a bird is suspected.

    from skymap.tiled import tiled_predict
    boxes = tiled_predict(model, image_bgr, imgsz=800, tile=800, overlap=0.2)
    # -> np.ndarray [N, 6]: x1 y1 x2 y2 conf cls   (pixels of the original image)

Also has ap50() — a small VOC-style AP evaluator, so tiled and normal
inference can be scored the same way on the human-labelled test sets.
"""

from __future__ import annotations

import numpy as np


def _tiles(W: int, H: int, tile: int, overlap: float):
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < W:
        xs.append(W - tile)
    if ys[-1] + tile < H:
        ys.append(H - tile)
    return [(x, y) for y in ys for x in xs]


def nms(boxes: np.ndarray, iou: float = 0.5) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    keep = []
    for c in np.unique(boxes[:, 5]):
        b = boxes[boxes[:, 5] == c]
        b = b[np.argsort(-b[:, 4])]
        while len(b):
            keep.append(b[0])
            if len(b) == 1:
                break
            xx1 = np.maximum(b[0, 0], b[1:, 0]); yy1 = np.maximum(b[0, 1], b[1:, 1])
            xx2 = np.minimum(b[0, 2], b[1:, 2]); yy2 = np.minimum(b[0, 3], b[1:, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            a0 = (b[0, 2] - b[0, 0]) * (b[0, 3] - b[0, 1])
            a1 = (b[1:, 2] - b[1:, 0]) * (b[1:, 3] - b[1:, 1])
            b = b[1:][inter / (a0 + a1 - inter + 1e-9) < iou]
    return np.array(keep).reshape(-1, 6)


def _pred(model, img, imgsz, conf, device, classes=None) -> np.ndarray:
    r = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False, classes=classes)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 6))
    return np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                           r.boxes.cls.cpu().numpy()[:, None]], 1)


def tiled_predict(model, img: np.ndarray, imgsz: int = 800, tile: int = 800, overlap: float = 0.2,
                  conf: float = 0.05, device=None, classes=None, iou: float = 0.5,
                  include_full: bool = True) -> np.ndarray:
    H, W = img.shape[:2]
    out = [_pred(model, img, imgsz, conf, device, classes)] if include_full else []
    if max(W, H) > tile * 1.1:
        for x0, y0 in _tiles(W, H, tile, overlap):
            crop = img[y0:y0 + tile, x0:x0 + tile]
            b = _pred(model, np.ascontiguousarray(crop), imgsz, conf, device, classes)
            if len(b):
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                out.append(b)
    allb = np.concatenate(out) if out else np.zeros((0, 6))
    return nms(allb, iou)


# ---------------------------------------------------------------- scoring
def _iou_1n(a, B):
    xx1 = np.maximum(a[0], B[:, 0]); yy1 = np.maximum(a[1], B[:, 1])
    xx2 = np.minimum(a[2], B[:, 2]); yy2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def ap50(preds: list[np.ndarray], gts: list[np.ndarray], cls: int, iou_thr: float = 0.5) -> float:
    """preds[i]: [N,6] x1y1x2y2 conf cls; gts[i]: [M,5] cls x1y1x2y2. All-point interpolated AP."""
    recs, n_gt = [], 0
    for i, (p, g) in enumerate(zip(preds, gts)):
        gc = g[g[:, 0] == cls][:, 1:] if len(g) else np.zeros((0, 4))
        n_gt += len(gc)
        pc = p[p[:, 5] == cls] if len(p) else np.zeros((0, 6))
        for row in pc:
            recs.append((row[4], i, row[:4]))
    if n_gt == 0:
        return float("nan")
    recs.sort(key=lambda r: -r[0])
    used = {}
    tp = np.zeros(len(recs)); fp = np.zeros(len(recs))
    for k, (_, i, box) in enumerate(recs):
        g = gts[i]
        gc = g[g[:, 0] == cls][:, 1:] if len(g) else np.zeros((0, 4))
        if len(gc):
            ious = _iou_1n(box, gc)
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not used.get((i, j)):
                used[(i, j)] = True
                tp[k] = 1
                continue
        fp[k] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
