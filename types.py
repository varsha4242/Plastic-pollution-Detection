"""Shared result types for every detector / segmenter in the project.

YOLOv8/YOLO11 (boxes), YOLO11-Seg (boxes + polygons), U-Net and DeepLabV3+
(semantic masks -> connected components -> polygons) ALL return the same
`DetectionResult`, so the pipeline, features, dashboard and comparison code
never need to care which model produced it.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    box_xyxy: List[float]                     # [x1, y1, x2, y2] px
    confidence: float
    class_name: str = "plastic"
    polygon: Optional[List[List[float]]] = None   # [[x, y], ...] px (segmentation only)

    @property
    def box_area(self) -> float:
        x1, y1, x2, y2 = self.box_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    model_name: str = ""
    tiled: bool = False
    n_tiles: int = 1
    inference_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def average_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return float(np.mean([d.confidence for d in self.detections]))

    @property
    def has_masks(self) -> bool:
        return bool(self.detections) and all(d.polygon for d in self.detections)

    @property
    def coverage_source(self) -> str:
        return "mask" if self.has_masks else "bbox"

    def filter(self, conf: float) -> "DetectionResult":
        """Re-threshold without re-running inference (used by the dashboard's
        live confidence slider)."""
        kept = [d for d in self.detections if d.confidence >= conf]
        return DetectionResult(kept, self.image_width, self.image_height, self.model_name,
                               self.tiled, self.n_tiles, self.inference_ms)

    def mask(self) -> np.ndarray:
        """Union binary mask (uint8 HxW). Uses real polygons when every
        detection has one, otherwise falls back to filled bounding boxes."""
        from src.detection.mask_utils import detections_to_mask
        return detections_to_mask(self.detections, self.image_height, self.image_width)

    def coverage_percent(self) -> float:
        """% of the image covered by plastic. TRUE pixel coverage when the
        model produced masks; otherwise the union of bounding boxes, which
        OVER-estimates real coverage (see `coverage_source`)."""
        if not self.detections or not self.image_width or not self.image_height:
            return 0.0
        m = self.mask()
        return round(100.0 * float(m.sum()) / float(m.size), 3)

    def density_per_mpx(self) -> float:
        """Objects per megapixel -- resolution-independent density."""
        mpx = (self.image_width * self.image_height) / 1e6
        return round(self.count / mpx, 2) if mpx else 0.0
