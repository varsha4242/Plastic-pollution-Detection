"""
Plastic detector -- one wrapper for YOLOv8, YOLO11 and YOLO11-Seg weights.

    PlasticDetector()                                   # shipped YOLOv8m (water)
    PlasticDetector(YOLO11_DET_WEIGHTS)                 # your fine-tuned YOLO11
    PlasticDetector(YOLO11_SEG_WEIGHTS)                 # YOLO11-Seg -> real masks

What changed vs. v1
  * Tiled inference (see tiling.py) so tiny plastic in big drone frames is
    still detected. `tiling="auto"` turns it on when the image's long side is
    > TILE_AUTO_MIN_SIDE.
  * Segmentation weights are detected automatically (model.task == "segment");
    coverage % then comes from real mask pixels instead of bbox area.
  * `predict(..., conf=0.05)` + `DetectionResult.filter(conf)` lets the
    dashboard re-threshold instantly without re-running the network.

Honest note: this file cannot make a model more accurate than the data it was
trained on. Tiling fixes a *resolution mismatch*; it does not replace labelled
training data. See README section "What limits accuracy".
"""
import os
import sys
import time
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.detection.types import Detection, DetectionResult          # re-exported (back-compat)
from src.detection.tiling import make_tiles, merge_boxes
from src.detection.visualize import draw_detections
from src.utils.config import (
    WATER_YOLO_WEIGHTS, DETECTION_CONF_THRESHOLD, DETECTION_IOU_THRESHOLD,
    TILE_SIZE, TILE_OVERLAP, TILE_AUTO_MIN_SIDE, NMS_IOU_MERGE,
)

__all__ = ["Detection", "DetectionResult", "PlasticDetector"]


def read_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)      # honours EXIF orientation
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


class PlasticDetector:
    def __init__(self, weights_path: str = WATER_YOLO_WEIGHTS,
                 conf: float = DETECTION_CONF_THRESHOLD,
                 iou: float = DETECTION_IOU_THRESHOLD,
                 imgsz: int = 640, tiling: str = "auto",
                 name: Optional[str] = None, model=None):
        """tiling: "auto" | "on" | "off".   `model` lets tests inject a fake."""
        self.weights_path = weights_path
        self.conf, self.iou, self.imgsz, self.tiling = conf, iou, imgsz, tiling
        self.name = name or os.path.splitext(os.path.basename(weights_path))[0]

        if model is not None:
            self.model = model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as e:
                raise ImportError("ultralytics is not installed. Run: pip install ultralytics") from e
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"YOLO weights not found at {weights_path}.")
            self.model = YOLO(weights_path)
        self.is_seg = getattr(self.model, "task", "detect") == "segment"

    # ------------------------------------------------------------------ core
    def _run(self, images: List[np.ndarray], conf: float) -> list:
        return self.model.predict(source=images, conf=conf, iou=self.iou, imgsz=self.imgsz,
                                  verbose=False, retina_masks=self.is_seg)

    @staticmethod
    def _extract(result, dx: int = 0, dy: int = 0) -> List[Detection]:
        out = []
        if result.boxes is None or len(result.boxes) == 0:
            return out
        xyxy = result.boxes.xyxy.cpu().numpy() if hasattr(result.boxes.xyxy, "cpu") else np.asarray(result.boxes.xyxy)
        cf = result.boxes.conf.cpu().numpy() if hasattr(result.boxes.conf, "cpu") else np.asarray(result.boxes.conf)
        polys = None
        if getattr(result, "masks", None) is not None:
            polys = result.masks.xy
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            poly = None
            if polys is not None and i < len(polys) and len(polys[i]) >= 3:
                poly = [[float(px) + dx, float(py) + dy] for px, py in polys[i]]
            out.append(Detection([x1 + dx, y1 + dy, x2 + dx, y2 + dy], float(cf[i]), "plastic", poly))
        return out

    def _use_tiling(self, w: int, h: int, tiling: Optional[str]) -> bool:
        mode = tiling or self.tiling
        if mode == "on":
            return max(w, h) > TILE_SIZE
        if mode == "off":
            return False
        return max(w, h) > TILE_AUTO_MIN_SIDE

    def predict_array(self, img: np.ndarray, conf: Optional[float] = None,
                      tiling: Optional[str] = None) -> DetectionResult:
        conf = self.conf if conf is None else conf
        h, w = img.shape[:2]
        t0 = time.perf_counter()

        if not self._use_tiling(w, h, tiling):
            dets = self._extract(self._run([img], conf)[0])
            tiled, n_tiles = False, 1
        else:
            tiles = make_tiles(w, h, TILE_SIZE, TILE_OVERLAP)
            dets: List[Detection] = []
            B = 8                                            # tiles per forward pass (4 GB VRAM friendly)
            for s in range(0, len(tiles), B):
                chunk = tiles[s:s + B]
                results = self._run([img[y0:y1, x0:x1] for x0, y0, x1, y1 in chunk], conf)
                for (x0, y0, _, _), r in zip(chunk, results):
                    dets.extend(self._extract(r, x0, y0))
            # one global pass catches objects bigger than a tile
            dets.extend(self._extract(self._run([img], conf)[0]))
            keep = merge_boxes([d.box_xyxy for d in dets], [d.confidence for d in dets],
                               iou_thr=NMS_IOU_MERGE)
            dets = [dets[i] for i in keep]
            tiled, n_tiles = True, len(tiles)

        return DetectionResult(dets, w, h, self.name, tiled, n_tiles,
                               round((time.perf_counter() - t0) * 1000, 1))

    def predict(self, image_path: str, conf: Optional[float] = None,
                tiling: Optional[str] = None) -> DetectionResult:
        return self.predict_array(read_image_bgr(image_path), conf, tiling)

    def predict_and_annotate(self, image_path: str, save_path: str) -> DetectionResult:
        img = read_image_bgr(image_path)
        res = self.predict_array(img)
        cv2.imwrite(save_path, draw_detections(img, res.detections, show_boxes=True,
                                               show_masks=res.has_masks))
        return res
