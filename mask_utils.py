"""Mask <-> polygon <-> detection conversions (OpenCV + numpy only)."""
from typing import List, Optional

import cv2
import numpy as np

from src.detection.types import Detection


def polygons_to_mask(polygons: List[List[List[float]]], height: int, width: int) -> np.ndarray:
    m = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        pts = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m


def detections_to_mask(detections: List[Detection], height: int, width: int) -> np.ndarray:
    """Union mask. Detections that have a polygon use it; the rest fall back
    to their bounding box."""
    m = np.zeros((height, width), dtype=np.uint8)
    for d in detections:
        if d.polygon and len(d.polygon) >= 3:
            pts = np.round(np.asarray(d.polygon, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in d.box_xyxy]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                m[y1:y2, x1:x2] = 1
    return m


def mask_to_detections(binary_mask: np.ndarray, prob_map: Optional[np.ndarray] = None,
                       min_area_px: int = 12, class_name: str = "plastic") -> List[Detection]:
    """Semantic mask -> instances via connected components (U-Net /
    DeepLabV3+ produce one mask; the pipeline wants countable objects).
    Confidence = mean foreground probability inside the component."""
    m = (binary_mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_px:
            continue
        comp = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        poly = c.reshape(-1, 2).astype(float).tolist()
        if len(poly) < 3:                                   # 1-2 px blobs: use the box corners
            poly = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        conf = float(prob_map[comp.astype(bool)].mean()) if prob_map is not None else 1.0
        out.append(Detection([float(x), float(y), float(x + w), float(y + h)], conf, class_name, poly))
    return out
