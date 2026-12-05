"""
Model Arena: evaluate EVERY available model on the same images with the same
metrics and write outputs/reports/model_comparison.json (read by the dashboard).

    python compare_models.py                       # all models on the shipped 15-image valid set
    python compare_models.py --holdout-only        # only scenes held out by the segmentation training
    python compare_models.py --images D/images --labels D/labels

Metrics (identical for every model):
  object precision / recall / F1 @ IoU 0.5 (boxes; for U-Net/DeepLab the boxes are
  connected components of the mask), count MAE, pixel IoU/Dice vs the PSEUDO masks
  (weak ground truth -- see pseudo_masks.py), and latency.
Models whose weights don't exist are listed as 'not_trained'. Nothing is estimated.
"""
import argparse
import glob
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

from src.evaluation.matching import match_boxes, prf
from src.detection import model_zoo
from src.detection.detector import read_image_bgr
from src.segmentation.metrics import mask_metrics, aggregate
from src.segmentation.pseudo_masks import read_yolo_boxes, scene_id
from src.utils.config import (WATER_DETECTION_RAW_DIR, SEG_DATA_DIR, REPORTS_DIR, MODEL_COMPARISON_REPORT,
                              DETECTION_CONF_THRESHOLD)


def _holdout_scenes():
    for arch in ("unet", "deeplabv3plus"):
        p = os.path.join(REPORTS_DIR, f"seg_train_{arch}.json")
        if os.path.exists(p):
            return set(json.load(open(p)).get("val_scenes", []))
    return set()


def evaluate_model(key, items, conf):
    model = model_zoo.load(key)
    tp = fp = fn = 0
    count_err, per_mask, lat = [], [], []
    for ip, gt_boxes, gt_mask in items:
        img = read_image_bgr(ip)
        res = model.predict_array(img, conf=conf)
        lat.append(res.inference_ms)
        t, f, n = match_boxes([d.box_xyxy for d in res.detections], [d.confidence for d in res.detections], gt_boxes)
        tp += t; fp += f; fn += n
        count_err.append(abs(res.count - len(gt_boxes)))
        if gt_mask is not None and (res.has_masks or model_zoo.BY_KEY[key].family == "semantic"):
            per_mask.append(mask_metrics(res.mask(), gt_mask))
    out = {**prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "count_mae": round(float(np.mean(count_err)), 2),
           "latency_ms": round(float(np.mean(lat)), 1), "conf_used": conf}
    if per_mask:
        out["pixel"] = aggregate(per_mask)
        out["pixel_note"] = "vs PSEUDO masks (weak ground truth)"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(WATER_DETECTION_RAW_DIR, "valid", "images"))
    ap.add_argument("--labels", default=os.path.join(WATER_DETECTION_RAW_DIR, "valid", "labels"))
    ap.add_argument("--conf", type=float, default=DETECTION_CONF_THRESHOLD)
    ap.add_argument("--holdout-only", action="store_true")
    a = ap.parse_args()

    hold = _holdout_scenes() if a.holdout_only else set()
    items = []
    for ip in sorted(glob.glob(os.path.join(a.images, "*.[jp][pn]g"))):
        name = os.path.basename(ip)
        if hold and scene_id(name) not in hold:
            continue
        img = cv2.imread(ip); H, W = img.shape[:2]
        stem = os.path.splitext(name)[0]
        gt = read_yolo_boxes(os.path.join(a.labels, stem + ".txt"), W, H)
        mp = os.path.join(SEG_DATA_DIR, "masks", stem + ".png")
        items.append((ip, gt, (cv2.imread(mp, 0) > 127).astype(np.uint8) if os.path.exists(mp) else None))
    if not items:
        raise SystemExit("No evaluation images found.")

    scenes = sorted({scene_id(os.path.basename(i[0])) for i in items})
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"),
              "eval_set": {"n_images": len(items), "n_unique_scenes": len(scenes), "scenes": scenes,
                           "holdout_only": bool(hold),
                           "note": "Few unique scenes -> treat as indicative. Segmenters trained on pseudo-masks from "
                                   "these same photos should only be judged with --holdout-only."},
              "models": {}}
    for spec in model_zoo.REGISTRY:
        entry = {"label": spec.label, "role": spec.role}
        if not os.path.exists(spec.weights):
            entry.update(status="not_trained", train_cmd=spec.train_cmd)
        else:
            try:
                entry.update(status="ok", **evaluate_model(spec.key, items, a.conf))
            except Exception as e:
                entry.update(status="error", error=f"{type(e).__name__}: {e}")
        report["models"][spec.key] = entry
        print(f"{spec.label:28s} {entry['status']:12s}", {k: entry[k] for k in ("precision", "recall", "f1") if k in entry})

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(MODEL_COMPARISON_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved", MODEL_COMPARISON_REPORT)


if __name__ == "__main__":
    main()
