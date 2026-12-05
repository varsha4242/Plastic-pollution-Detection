"""
Weak (pseudo) mask generation from YOLO bounding-box labels.

WHY: neither provided dataset has segmentation masks, but U-Net / DeepLabV3+ /
YOLO11-Seg need them. This module *refines each labelled box into a pixel mask*:

  * box >= 24 px on its short side -> GrabCut initialised with the box
  * smaller boxes                   -> model the water/background colour from a
                                        ring around the box (Lab space, Mahalanobis
                                        distance) and Otsu-threshold inside the box
  * if the result is implausible (empty / whole box) -> filled ellipse fallback,
    and the object is counted under `fallback` in the manifest

THESE ARE NOT HUMAN ANNOTATIONS. They are good enough to bootstrap training and
to give a rough pixel-coverage estimate, but a model trained on them can at best
imitate this heuristic. For a trustworthy segmentation model, hand-correct a
subset of masks (CVAT / Label Studio / Roboflow) or use a real polygon dataset.
"""
import glob
import json
import os
import re
from typing import Dict, List, Tuple

import cv2
import numpy as np


def read_yolo_boxes(label_path: str, w: int, h: int) -> List[Tuple[int, int, int, int]]:
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    for line in open(label_path).read().strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = [float(v) for v in p[1:5]]
        x1, y1 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
        x2, y2 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
        boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
    return boxes


def _ellipse(shape, box):
    m = np.zeros(shape, np.uint8)
    x1, y1, x2, y2 = box
    cv2.ellipse(m, ((x1 + x2) // 2, (y1 + y2) // 2), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 1, -1)
    return m


def refine_box(img_bgr: np.ndarray, box, ring: int = 8) -> Tuple[np.ndarray, str]:
    """Returns (full-size 0/1 mask for this object, method)."""
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    out = np.zeros((H, W), np.uint8)
    if bw < 2 or bh < 2:
        return _ellipse((H, W), (x1, y1, max(x2, x1 + 2), max(y2, y1 + 2))), "fallback"

    rx1, ry1, rx2, ry2 = max(0, x1 - ring), max(0, y1 - ring), min(W, x2 + ring), min(H, y2 + ring)
    region = img_bgr[ry1:ry2, rx1:rx2]
    bx1, by1, bx2, by2 = x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1
    method, local = "", None

    if min(bw, bh) >= 24:
        try:
            gc = np.zeros(region.shape[:2], np.uint8)
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(region, gc, (bx1, by1, bx2 - bx1, by2 - by1), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
            local = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
            method = "grabcut"
        except Exception:
            local = None
    if local is None:
        lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)
        inside = np.zeros(region.shape[:2], bool); inside[by1:by2, bx1:bx2] = True
        bg = lab[~inside]
        if len(bg) >= 12:
            mu = bg.mean(0); cov = np.cov(bg.T) + np.eye(3) * 4.0
            inv = np.linalg.inv(cov)
            diff = lab - mu
            d = np.sqrt(np.einsum("...i,ij,...j->...", diff, inv, diff))
            din = d[by1:by2, bx1:bx2]
            d8 = np.clip(din / max(din.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
            _, th = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            local = np.zeros(region.shape[:2], np.uint8)
            local[by1:by2, bx1:bx2] = (th > 0).astype(np.uint8)
            method = "ring_otsu"

    if local is not None:
        # keep the box interior only, tidy, keep the biggest blob
        box_only = np.zeros_like(local); box_only[by1:by2, bx1:bx2] = 1
        local = local * box_only
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(local, connectivity=8)
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            local = (lab_ == k).astype(np.uint8)
        frac = local.sum() / max(1, bw * bh)
        if 0.15 <= frac <= 0.97:
            out[ry1:ry2, rx1:rx2] = local
            return out, method
    return _ellipse((H, W), box), "fallback"


def pseudo_mask_for_image(img_bgr: np.ndarray, boxes) -> Tuple[np.ndarray, Dict[str, int]]:
    H, W = img_bgr.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    stats: Dict[str, int] = {}
    for b in boxes:
        m, method = refine_box(img_bgr, b)
        mask |= m
        stats[method] = stats.get(method, 0) + 1
    return mask, stats


def scene_id(filename: str) -> str:
    """Roboflow exports name augmentations '<orig>_jpg.rf.<hash>.jpg'; the
    prefix identifies the source photo. Needed for LEAK-FREE splits (all
    augmentations of one photo must stay in the same split)."""
    return re.split(r"_jpg\.rf\.|\.rf\.", os.path.splitext(filename)[0])[0]


def masks_to_yolo_seg_labels(mask: np.ndarray, out_path: str, min_area: int = 6) -> int:
    """Writes a YOLO-seg .txt (class 0 + normalised polygon per blob)."""
    H, W = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(float)
        lines.append("0 " + " ".join(f"{x / W:.6f} {y / H:.6f}" for x, y in pts))
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    return len(lines)


def build_pseudo_dataset(images_dir: str, labels_dir: str, out_dir: str) -> dict:
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels_seg"), exist_ok=True)
    manifest, totals = [], {}
    for ip in sorted(glob.glob(os.path.join(images_dir, "*.[jp][pn]g"))):
        name = os.path.basename(ip)
        img = cv2.imread(ip)
        if img is None:
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(name)[0]
        boxes = read_yolo_boxes(os.path.join(labels_dir, stem + ".txt"), W, H)
        mask, stats = pseudo_mask_for_image(img, boxes)
        cv2.imwrite(os.path.join(out_dir, "images", name), img)
        cv2.imwrite(os.path.join(out_dir, "masks", stem + ".png"), mask * 255)
        masks_to_yolo_seg_labels(mask, os.path.join(out_dir, "labels_seg", stem + ".txt"))
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + v
        manifest.append({"image": name, "scene": scene_id(name), "n_objects": len(boxes),
                         "mask_pct": round(100 * float(mask.mean()), 3), "methods": stats})
    info = {"note": "PSEUDO masks refined from bounding boxes -- not human annotations.",
            "n_images": len(manifest), "n_scenes": len({m["scene"] for m in manifest}),
            "method_totals": totals, "images": manifest}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


if __name__ == "__main__":
    import argparse
    from src.utils.config import WATER_DETECTION_RAW_DIR, SEG_DATA_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(WATER_DETECTION_RAW_DIR, "valid", "images"))
    ap.add_argument("--labels", default=os.path.join(WATER_DETECTION_RAW_DIR, "valid", "labels"))
    ap.add_argument("--out", default=SEG_DATA_DIR)
    a = ap.parse_args()
    info = build_pseudo_dataset(a.images, a.labels, a.out)
    print(json.dumps({k: v for k, v in info.items() if k != "images"}, indent=2))
