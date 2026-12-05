"""Sliced-inference helpers (pure numpy -- no torch, fully unit-testable).

Why: the shipped detector was trained on 640 px images with ~14 px plastic
objects. Feeding it a 3992x2992 drone frame at imgsz=640 shrinks those
objects to ~2 px and they vanish. Running the model on native-resolution
640 px tiles and merging the results keeps the objects at the scale the
model was trained on.
"""
from typing import List, Sequence, Tuple

import numpy as np


def make_tiles(width: int, height: int, tile: int = 640, overlap: float = 0.2) -> List[Tuple[int, int, int, int]]:
    """Returns (x0, y0, x1, y1) tiles covering the full image. The last
    row/column is shifted inward so every tile is a full `tile` px (except
    when the image itself is smaller)."""
    if width <= tile and height <= tile:
        return [(0, 0, width, height)]
    stride = max(1, int(tile * (1.0 - overlap)))

    def starts(size):
        if size <= tile:
            return [0]
        xs = list(range(0, size - tile + 1, stride))
        if xs[-1] + tile < size:
            xs.append(size - tile)
        return xs

    return [(x, y, min(x + tile, width), min(y + tile, height))
            for y in starts(height) for x in starts(width)]


def _iou_ios(box: np.ndarray, others: np.ndarray):
    ix1 = np.maximum(box[0], others[:, 0]); iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2]); iy2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
    b = np.clip(others[:, 2] - others[:, 0], 0, None) * np.clip(others[:, 3] - others[:, 1], 0, None)
    iou = inter / np.maximum(a + b - inter, 1e-9)
    ios = inter / np.maximum(np.minimum(a, b), 1e-9)      # intersection over the SMALLER box
    return iou, ios


def merge_boxes(boxes: Sequence[Sequence[float]], scores: Sequence[float],
                iou_thr: float = 0.5, ios_thr: float = 0.8) -> List[int]:
    """Cross-tile duplicate removal. Plain NMS is not enough for tiling:
    an object cut by a tile border shows up as a partial box in one tile and
    a different partial/full box in the neighbour (low IoU, high IoS).
    Boxes are grouped if IoU > iou_thr OR IoS > ios_thr. Returns the indices
    of kept boxes (highest score of each group)."""
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s)
    alive = np.ones(len(b), dtype=bool)
    keep = []
    for i in order:
        if not alive[i]:
            continue
        keep.append(int(i))
        alive[i] = False
        rest = np.where(alive)[0]
        if rest.size:
            iou, ios = _iou_ios(b[i], b[rest])
            dup = (iou > iou_thr) | (ios > ios_thr)
            alive[rest[dup]] = False
    return keep
