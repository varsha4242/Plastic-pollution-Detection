"""Inference wrapper for U-Net / DeepLabV3+ with the SAME interface as
PlasticDetector.predict_array -> DetectionResult, so the pipeline treats
every model identically. Uses overlapped sliding-window inference so any
image size works and objects stay at their training scale."""
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.detection.mask_utils import mask_to_detections
from src.detection.tiling import make_tiles
from src.detection.types import DetectionResult
from src.utils.config import SEG_INPUT_SIZE, SEG_THRESHOLD


class SemanticSegmenter:
    def __init__(self, weights_path: str, name: Optional[str] = None, threshold: float = SEG_THRESHOLD,
                 min_area_px: int = 8):
        import torch
        from src.segmentation.models import build_seg_model
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"{weights_path} not found. Train it: python -m src.segmentation.train")
        ckpt = torch.load(weights_path, map_location="cpu")
        self.arch = ckpt["arch"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_seg_model(self.arch, pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.name = name or self.arch
        self.threshold, self.min_area_px = threshold, min_area_px

    def predict_prob(self, img_bgr: np.ndarray) -> np.ndarray:
        import torch
        from src.segmentation.dataset import normalize
        S = SEG_INPUT_SIZE
        H, W = img_bgr.shape[:2]
        acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
        tiles = make_tiles(W, H, S, 0.25)
        for s in range(0, len(tiles), 4):
            chunk = tiles[s:s + 4]
            batch = []
            for x0, y0, x1, y1 in chunk:
                crop = img_bgr[y0:y1, x0:x1]
                ph, pw = S - crop.shape[0], S - crop.shape[1]
                if ph or pw:
                    crop = cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                batch.append(normalize(crop))
            with torch.no_grad():
                pr = torch.sigmoid(self.model(torch.stack(batch).to(self.device)))[:, 0].cpu().numpy()
            for (x0, y0, x1, y1), p in zip(chunk, pr):
                acc[y0:y1, x0:x1] += p[:y1 - y0, :x1 - x0]; cnt[y0:y1, x0:x1] += 1
        return acc / np.maximum(cnt, 1)

    def predict_array(self, img_bgr: np.ndarray, conf: Optional[float] = None, tiling: Optional[str] = None) -> DetectionResult:
        t0 = time.perf_counter()
        prob = self.predict_prob(img_bgr)
        thr = self.threshold if conf is None else max(conf, 0.05)
        dets = mask_to_detections(prob > thr, prob, self.min_area_px)
        H, W = img_bgr.shape[:2]
        return DetectionResult(dets, W, H, self.name, True, len(make_tiles(W, H, SEG_INPUT_SIZE, 0.25)),
                               round((time.perf_counter() - t0) * 1000, 1))
