"""Build a YOLO-seg training folder (images/labels x train/val + data.yaml) from
the pseudo-mask dataset, with a leak-free scene-level split. Torch-free."""
import os
import shutil

from src.segmentation.splits import list_pairs, scene_split


def build_yolo_seg_dataset(pseudo_dir: str, out_dir: str, val_fraction: float = 0.25) -> str:
    pairs = list_pairs(pseudo_dir)
    if not pairs:
        raise FileNotFoundError(f"No pseudo dataset in {pseudo_dir}. Run: python -m src.segmentation.pseudo_masks")
    tr, va, _ = scene_split(pairs, val_fraction)
    for split, items in (("train", tr), ("val", va or tr[:1])):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
        for ip, _ in items:
            stem = os.path.splitext(os.path.basename(ip))[0]
            shutil.copy(ip, os.path.join(out_dir, "images", split, os.path.basename(ip)))
            lp = os.path.join(pseudo_dir, "labels_seg", stem + ".txt")
            shutil.copy(lp, os.path.join(out_dir, "labels", split, stem + ".txt"))
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['plastic']\n")
    return yaml_path
