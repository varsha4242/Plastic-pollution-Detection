"""
End-to-end single-image analysis, following the project architecture:

  DRONE IMAGE -> preprocess -> DETECTOR (YOLOv8 / YOLO11)
                            -> SEGMENTER (YOLO11-Seg / U-Net / DeepLabV3+)  [optional]
              -> material sub-type of each object (confidence-gated)
              -> PLASTIC FEATURES (count, area, confidence, density, materials)
              -> pollution level
  (K-Means / DBSCAN / RF-XGBoost / A* / GA run downstream on many images: see dashboard.)

Coverage %:  if a segmenter is supplied the value is TRUE pixel coverage
(`coverage_source` = "mask:<model>"); otherwise it is the union of bounding
boxes ("bbox"), which over-estimates.  The source is always reported.
"""
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.detection.detector import PlasticDetector, read_image_bgr
from src.detection.types import DetectionResult
from src.detection.visualize import draw_detections
from src.hotspot.geo import extract_gps
from src.pipeline.preprocess import prepare
from src.utils.config import (
    POLLUTION_LEVEL_THRESHOLDS, MATERIAL_CLASSES, CLASSIFIER_WEIGHTS, CLASSIFIER_LABELS_FILE,
    IMG_SIZE, MATERIAL_MIN_CROP_PX, MATERIAL_MIN_CONF, DETECTIONS_DIR,
)


def pollution_level_from_coverage(coverage_pct: float) -> str:
    if coverage_pct < POLLUTION_LEVEL_THRESHOLDS["LOW"]:
        return "LOW"
    if coverage_pct < POLLUTION_LEVEL_THRESHOLDS["MODERATE"]:
        return "MODERATE"
    if coverage_pct < POLLUTION_LEVEL_THRESHOLDS["HIGH"]:
        return "HIGH"
    return "CRITICAL"


@dataclass
class ObjectResult:
    box_xyxy: List[float]
    confidence: float
    material_class: Optional[str] = None
    material_confidence: Optional[float] = None


@dataclass
class ImageAnalysis:
    image_path: str
    environment: str
    plastic_detected: bool
    object_count: int
    average_confidence: float                 # percent
    plastic_coverage_percent: float
    pollution_level: str
    objects: List[ObjectResult] = field(default_factory=list)
    annotated_image_path: Optional[str] = None
    # ---- v2 -------------------------------------------------------------
    model_name: str = ""
    segmenter_name: Optional[str] = None
    coverage_source: str = "bbox"             # "bbox" | "mask:<segmenter>"
    density_per_mpx: float = 0.0
    tiled: bool = False
    n_tiles: int = 1
    inference_ms: float = 0.0
    image_size: Tuple[int, int] = (0, 0)      # (w, h)
    material_mix: Dict[str, int] = field(default_factory=dict)
    gps: Optional[Tuple[float, float]] = None
    gps_source: str = "none"                  # "exif" | "none"  (dashboard adds "simulated"/"manual")
    raw_detection: Optional[DetectionResult] = field(default=None, repr=False)
    raw_segmentation: Optional[DetectionResult] = field(default=None, repr=False)

    def to_dict(self):
        d = asdict(self)
        d.pop("raw_detection", None); d.pop("raw_segmentation", None)
        return d


# ---------------------------------------------------------------- materials
_classifier_cache = {}


def _get_classifier():
    """Lazy-load. Returns (None, classes) if torch or the weights are unavailable --
    the pipeline then simply skips material sub-typing."""
    if "model" in _classifier_cache:
        return _classifier_cache["model"], _classifier_cache["classes"]
    _classifier_cache["model"], _classifier_cache["classes"] = None, MATERIAL_CLASSES
    if not os.path.exists(CLASSIFIER_WEIGHTS):
        return None, MATERIAL_CLASSES
    try:
        import json
        import torch
        from src.classification.model import load_classifier
        with open(CLASSIFIER_LABELS_FILE) as f:
            classes = json.load(f)["classes"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _classifier_cache["model"] = load_classifier(CLASSIFIER_WEIGHTS, num_classes=len(classes), device=device)
        _classifier_cache["classes"] = classes
    except Exception as e:
        print(f"[WARN] material classifier unavailable: {e}")
    return _classifier_cache["model"], _classifier_cache["classes"]


def classify_crops(crops_rgb: List[np.ndarray]) -> List[Tuple[Optional[str], Optional[float]]]:
    """Batch material classification. A crop is only labelled when it is at
    least MATERIAL_MIN_CROP_PX on both sides and the classifier is at least
    MATERIAL_MIN_CONF confident -- the classifier was trained on close-up
    frames, so tiny drone crops are out-of-domain and must not be trusted."""
    model, classes = _get_classifier()
    out: List[Tuple[Optional[str], Optional[float]]] = [(None, None)] * len(crops_rgb)
    if model is None or not crops_rgb:
        return out
    import torch
    from PIL import Image
    from src.classification.model import get_transforms
    tf = get_transforms(IMG_SIZE, train=False)
    idx = [i for i, c in enumerate(crops_rgb) if min(c.shape[:2]) >= MATERIAL_MIN_CROP_PX]
    device = next(model.parameters()).device
    for s in range(0, len(idx), 32):
        chunk = idx[s:s + 32]
        batch = torch.stack([tf(Image.fromarray(crops_rgb[i])) for i in chunk]).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1).cpu()
        for i, p in zip(chunk, probs):
            conf, k = float(p.max()), int(p.argmax())
            if conf >= MATERIAL_MIN_CONF:
                out[i] = (classes[k], conf)
    return out


# ---------------------------------------------------------------- main entry
def analyze_image(image_path: str, environment: str = "WATER",
                  detector: Optional[PlasticDetector] = None, annotate: bool = True,
                  output_dir: Optional[str] = None, segmenter=None,
                  conf: Optional[float] = None, tiling: Optional[str] = None,
                  classify_materials: bool = True, clahe: bool = False) -> ImageAnalysis:
    img = prepare(read_image_bgr(image_path), clahe=clahe)
    h, w = img.shape[:2]

    detector = detector or PlasticDetector()
    det: DetectionResult = detector.predict_array(img, conf=conf, tiling=tiling)
    seg: Optional[DetectionResult] = segmenter.predict_array(img, conf=conf, tiling=tiling) if segmenter else None

    # per-object material (batch, gated)
    crops = []
    for d in det.detections:
        x1, y1, x2, y2 = [max(0, int(v)) for v in d.box_xyxy]
        crops.append(cv2.cvtColor(img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)], cv2.COLOR_BGR2RGB))
    mats = classify_crops(crops) if classify_materials else [(None, None)] * len(crops)
    objects = [ObjectResult(d.box_xyxy, d.confidence, m, mc) for d, (m, mc) in zip(det.detections, mats)]
    mix: Dict[str, int] = {}
    for o in objects:
        if o.material_class:
            mix[o.material_class] = mix.get(o.material_class, 0) + 1

    if seg is not None:
        coverage, cov_src = seg.coverage_percent(), f"mask:{seg.model_name}"
    else:
        coverage = det.coverage_percent()
        cov_src = "mask:" + det.model_name if det.has_masks else "bbox"

    annotated_path = None
    if annotate:
        out_dir = output_dir or DETECTIONS_DIR
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        annotated_path = os.path.join(out_dir, f"{base}_detected.jpg")
        vis = draw_detections(img, seg.detections if seg else det.detections,
                              show_boxes=seg is None, show_masks=(seg is not None) or det.has_masks)
        if seg is not None:
            vis = draw_detections(vis, det.detections, show_boxes=True, show_masks=False)
        cv2.imwrite(annotated_path, vis)

    gps = extract_gps(image_path)
    return ImageAnalysis(
        image_path=image_path, environment=environment, plastic_detected=det.count > 0,
        object_count=det.count, average_confidence=round(det.average_confidence * 100, 1),
        plastic_coverage_percent=coverage, pollution_level=pollution_level_from_coverage(coverage),
        objects=objects, annotated_image_path=annotated_path,
        model_name=det.model_name, segmenter_name=seg.model_name if seg else None,
        coverage_source=cov_src, density_per_mpx=det.density_per_mpx(),
        tiled=det.tiled, n_tiles=det.n_tiles, inference_ms=det.inference_ms + (seg.inference_ms if seg else 0),
        image_size=(w, h), material_mix=mix, gps=gps, gps_source="exif" if gps else "none",
        raw_detection=det, raw_segmentation=seg,
    )


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--environment", default="WATER", choices=["LAND", "WATER"])
    args = parser.parse_args()
    print(json.dumps(analyze_image(args.image, environment=args.environment).to_dict(), indent=2, default=str))
