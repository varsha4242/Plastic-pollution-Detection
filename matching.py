"""Object-level detection metrics that work for ANY model (boxes from YOLO or
from connected components of a U-Net mask) so all models are compared on the
same footing. Pure numpy."""
from typing import Dict, List, Sequence, Tuple

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def match_boxes(pred_boxes: Sequence[Sequence[float]], pred_conf: Sequence[float],
                gt_boxes: Sequence[Sequence[float]], iou_thr: float = 0.5) -> Tuple[int, int, int]:
    """Greedy one-to-one matching by descending confidence -> (tp, fp, fn)."""
    P = np.asarray(pred_boxes, float).reshape(-1, 4); G = np.asarray(gt_boxes, float).reshape(-1, 4)
    if len(P) == 0:
        return 0, 0, len(G)
    order = np.argsort(-np.asarray(pred_conf, float))
    M = iou_matrix(P, G)
    used, tp = set(), 0
    for i in order:
        if M.shape[1] == 0:
            break
        j = int(np.argmax(np.where([k not in used for k in range(M.shape[1])], M[i], -1)))
        if M[i, j] >= iou_thr and j not in used:
            used.add(j); tp += 1
    return tp, len(P) - tp, len(G) - tp


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
