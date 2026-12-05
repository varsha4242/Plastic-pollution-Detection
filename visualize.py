"""Drawing helpers: boxes, translucent masks, heat overlay (OpenCV)."""
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.types import Detection

ACCENT = (200, 230, 0)      # BGR teal-green
MASK_COLOR = (60, 60, 255)  # BGR red-orange


def draw_detections(image_bgr: np.ndarray, detections: List[Detection], show_boxes: bool = True,
                    show_masks: bool = True, show_labels: bool = False, mask_alpha: float = 0.45,
                    material_labels: Optional[List[str]] = None) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thick = max(1, int(round(min(h, w) / 500)))
    if show_masks:
        overlay = out.copy()
        for d in detections:
            if d.polygon and len(d.polygon) >= 3:
                pts = np.round(np.asarray(d.polygon, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], MASK_COLOR)
        out = cv2.addWeighted(overlay, mask_alpha, out, 1 - mask_alpha, 0)
    if show_boxes:
        for i, d in enumerate(detections):
            x1, y1, x2, y2 = [int(round(v)) for v in d.box_xyxy]
            cv2.rectangle(out, (x1, y1), (x2, y2), ACCENT, thick)
            if show_labels:
                txt = f"{d.confidence:.2f}"
                if material_labels and i < len(material_labels) and material_labels[i]:
                    txt += f" {material_labels[i]}"
                cv2.putText(out, txt, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.3, thick * 0.35), ACCENT, 1, cv2.LINE_AA)
    return out


def density_heatmap(image_bgr: np.ndarray, detections: List[Detection], alpha: float = 0.55) -> np.ndarray:
    """Gaussian density of detection centres over the image."""
    h, w = image_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)
    for d in detections:
        cx = int((d.box_xyxy[0] + d.box_xyxy[2]) / 2); cy = int((d.box_xyxy[1] + d.box_xyxy[3]) / 2)
        if 0 <= cx < w and 0 <= cy < h:
            heat[cy, cx] += 1.0
    sigma = max(6, min(h, w) // 25)
    heat = cv2.GaussianBlur(heat, (0, 0), sigma)
    if heat.max() > 0:
        heat = heat / heat.max()
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (heat[..., None] * alpha).astype(np.float32)
    return (image_bgr * (1 - a) + colored * a).astype(np.uint8)


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
