"""One place that knows every model in the architecture, whether its weights
exist, and how to train/load it. Nothing here pretends a model exists: a model
whose weights file is missing is reported 'not trained' with the exact command
to create it."""
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.config import (WATER_YOLO_WEIGHTS, YOLO11_DET_WEIGHTS, YOLO11_SEG_WEIGHTS,
                              UNET_WEIGHTS, DEEPLABV3PLUS_WEIGHTS)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    role: str              # "detector" | "segmenter" | "both"
    family: str            # "yolo" | "semantic"
    weights: str
    blurb: str
    train_cmd: str


REGISTRY: List[ModelSpec] = [
    ModelSpec("yolov8m", "YOLOv8m (baseline)", "detector", "yolo", WATER_YOLO_WEIGHTS,
              "Provided ReWater water-plastic detector. Bounding boxes.", "(shipped with the project)"),
    ModelSpec("yolo11", "YOLO11 Detection", "detector", "yolo", YOLO11_DET_WEIGHTS,
              "Newer Ultralytics detector. Fine-tune on your labelled images.",
              "python train_yolo.py --task det --data <data.yaml>"),
    ModelSpec("yolo11seg", "YOLO11-Seg", "both", "yolo", YOLO11_SEG_WEIGHTS,
              "Instance segmentation: box + pixel mask per object -> true coverage %.",
              "python train_yolo.py --task seg --data <seg data.yaml>"),
    ModelSpec("unet", "U-Net (ResNet34)", "segmenter", "semantic", UNET_WEIGHTS,
              "Semantic segmentation baseline. One mask; objects = connected blobs.",
              "python -m src.segmentation.train --arch unet"),
    ModelSpec("deeplabv3plus", "DeepLabV3+ (ResNet34)", "segmenter", "semantic", DEEPLABV3PLUS_WEIGHTS,
              "Atrous-conv semantic segmentation; better context, coarser edges.",
              "python -m src.segmentation.train --arch deeplabv3plus"),
]
BY_KEY: Dict[str, ModelSpec] = {m.key: m for m in REGISTRY}


def status() -> List[dict]:
    out = []
    for m in REGISTRY:
        ok = os.path.exists(m.weights)
        out.append({"key": m.key, "label": m.label, "role": m.role, "family": m.family, "available": ok,
                    "size_mb": round(os.path.getsize(m.weights) / 1e6, 1) if ok else None,
                    "blurb": m.blurb, "train_cmd": m.train_cmd, "weights": m.weights})
    return out


def available(role: Optional[str] = None) -> List[ModelSpec]:
    return [m for m in REGISTRY if os.path.exists(m.weights) and (role is None or m.role in (role, "both"))]


_cache: Dict[str, object] = {}


def load(key: str, **kw):
    """Returns a PlasticDetector (YOLO family) or SemanticSegmenter (U-Net / DeepLabV3+).
    Both expose predict_array(img_bgr, conf=None, tiling=None) -> DetectionResult."""
    spec = BY_KEY[key]
    ck = key + repr(sorted(kw.items()))
    if ck in _cache:
        return _cache[ck]
    if not os.path.exists(spec.weights):
        raise FileNotFoundError(f"{spec.label}: weights not found ({spec.weights}). Train it with: {spec.train_cmd}")
    if spec.family == "yolo":
        from src.detection.detector import PlasticDetector
        obj = PlasticDetector(spec.weights, name=spec.key, **kw)
    else:
        from src.segmentation.infer import SemanticSegmenter
        obj = SemanticSegmenter(spec.weights, name=spec.key, **kw)
    _cache[ck] = obj
    return obj
