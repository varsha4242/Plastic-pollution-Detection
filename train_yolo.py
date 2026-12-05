"""
Train / fine-tune YOLO11 (detection) or YOLO11-Seg (instance segmentation).

    # detection -- you need a YOLO-format dataset WITH training images
    python train_yolo.py --task det --data path/to/data.yaml

    # instance segmentation on real polygon labels (Roboflow "YOLOv8/11" export, COCO-seg -> YOLO, ...)
    python train_yolo.py --task seg --data path/to/seg_data.yaml

    # SMOKE TEST ONLY: YOLO11-Seg on the pseudo-masks built from the 15 shipped images
    python train_yolo.py --task seg --from-pseudo

Defaults are tuned for a 4 GB GPU and tiny aerial objects (imgsz 960, batch 4,
AMP, flips, mosaic that switches off for the last epochs, cosine LR, early stop).
On success the best weights are copied to models/yolo/yolo11_plastic_{det,seg}.pt
and are picked up automatically by the pipeline and dashboard.

HONEST NOTE: the shipped data.yaml points at train/images that are NOT in the
zip, so it cannot be trained on. This script checks that and tells you.
"""
import argparse
import json
import os
import shutil

from src.utils.config import (YOLO11_DET_WEIGHTS, YOLO11_SEG_WEIGHTS, SEG_DATA_DIR, PROCESSED_DIR,
                              REPORTS_DIR, RANDOM_SEED)


def resolve_split_dir(yaml_path: str, key: str):
    """Mirror Ultralytics' path resolution (incl. its '../' fallback) -> existing dir or None."""
    import yaml
    cfg = yaml.safe_load(open(yaml_path))
    if key not in cfg:
        return None
    root = cfg.get("path") or os.path.dirname(os.path.abspath(yaml_path))
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), root)
    rel = cfg[key]
    for cand in (os.path.join(root, rel), os.path.join(root, rel[3:]) if rel.startswith("../") else None):
        if cand and os.path.isdir(os.path.normpath(cand)):
            return os.path.normpath(cand)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "seg"], default="det")
    ap.add_argument("--data", default=None)
    ap.add_argument("--from-pseudo", action="store_true", help="seg smoke test on pseudo-masks")
    ap.add_argument("--model", default=None, help="start weights (default yolo11s.pt / yolo11s-seg.pt)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    a = ap.parse_args()

    if a.from_pseudo:
        if a.task != "seg":
            raise SystemExit("--from-pseudo only makes sense with --task seg")
        from src.segmentation.yolo_export import build_yolo_seg_dataset
        a.data = build_yolo_seg_dataset(SEG_DATA_DIR, os.path.join(PROCESSED_DIR, "yolo_seg_pseudo"))
        print("[WARN] Pseudo-mask smoke test: 5 unique photos. This proves the pipeline runs; it does NOT "
              "produce a model you should trust.")
    if not a.data:
        raise SystemExit("Provide --data <data.yaml> (or --from-pseudo for the seg smoke test).")

    train_dir = resolve_split_dir(a.data, "train")
    if train_dir is None:
        raise SystemExit(
            f"\n[STOP] The 'train' images referenced by {a.data} do not exist on disk.\n"
            "The ReWater zip only contains the 15 validation images, so this dataset cannot be trained on.\n"
            "Export the FULL dataset (train/valid/test) from Roboflow in 'YOLOv8/YOLO11' format (for --task seg\n"
            "use a polygon-labelled dataset), point --data at its data.yaml and run again.")
    n_train = len([f for f in os.listdir(train_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    print(f"[INFO] {n_train} training images in {train_dir}")

    from ultralytics import YOLO
    start = a.model or ("yolo11s-seg.pt" if a.task == "seg" else "yolo11s.pt")
    model = YOLO(start)
    name = f"plastic_yolo11_{a.task}"
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience, workers=2,
        amp=True, cos_lr=True, seed=RANDOM_SEED, close_mosaic=15, mosaic=1.0, mixup=0.0,
        copy_paste=0.1 if a.task == "seg" else 0.0, scale=0.5, fliplr=0.5, flipud=0.5, degrees=0.0,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, project=os.path.join("outputs", "training"), name=name, exist_ok=True,
        plots=True)

    best = os.path.join("outputs", "training", name, "weights", "best.pt")
    dest = YOLO11_SEG_WEIGHTS if a.task == "seg" else YOLO11_DET_WEIGHTS
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy(best, dest)
    m = YOLO(dest).val(data=a.data, imgsz=a.imgsz, verbose=False)
    rep = {"task": a.task, "start_weights": start, "n_train_images": n_train, "imgsz": a.imgsz,
           "box": {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50),
                   "mAP50-95": float(m.box.map)}}
    if a.task == "seg" and hasattr(m, "seg"):
        rep["mask"] = {"precision": float(m.seg.mp), "recall": float(m.seg.mr), "mAP50": float(m.seg.map50),
                       "mAP50-95": float(m.seg.map)}
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, f"yolo11_{a.task}_train.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    print(f"[DONE] weights -> {dest}\nNow run:  python compare_models.py")


if __name__ == "__main__":
    main()
