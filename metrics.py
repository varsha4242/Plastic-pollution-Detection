"""Pixel-level segmentation metrics (numpy only)."""
from typing import Dict

import numpy as np


def mask_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = float(np.logical_and(p, g).sum()); fp = float(np.logical_and(p, ~g).sum()); fn = float(np.logical_and(~p, g).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0          # both empty -> perfect
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    return {"iou": iou, "dice": dice,
            "precision": tp / (tp + fp) if (tp + fp) else (1.0 if not fn else 0.0),
            "recall": tp / (tp + fn) if (tp + fn) else 1.0}


def aggregate(per_image: list) -> Dict[str, float]:
    """Mean of each metric over images."""
    if not per_image:
        return {}
    return {k: round(float(np.mean([m[k] for m in per_image])), 4) for k in per_image[0]}
