"""
Runs the whole training chain in the order of the architecture diagram, then
builds the comparison report the dashboard's Model Arena reads.

    python train_all.py                      # classifier(grouped) -> risk -> pseudo masks -> U-Net -> DeepLabV3+ -> compare
    python train_all.py --yolo-data D/data.yaml --yolo-seg-data S/data.yaml   # + YOLO11 det / seg
    python train_all.py --skip classifier unet

Each step is independent; a failing step is reported and the chain continues.
"""
import argparse
import subprocess
import sys


def run(title, cmd):
    print(f"\n{'=' * 70}\n>>> {title}\n$ {' '.join(cmd)}\n{'=' * 70}")
    rc = subprocess.call([sys.executable] + cmd)
    print(f"<<< {title}: {'OK' if rc == 0 else f'FAILED (exit {rc})'}")
    return rc == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-data"); ap.add_argument("--yolo-seg-data")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--seg-epochs", default="60")
    a = ap.parse_args()
    steps = [
        ("classifier", "Material classifier (unseen-video validation)", ["train_classifier.py", "--epochs", "25", "--grouped"]),
        ("risk", "Risk models RF vs XGBoost", ["train_risk_model.py"]),
        ("pseudo", "Pseudo masks from boxes", ["-m", "src.segmentation.pseudo_masks"]),
        ("unet", "U-Net", ["-m", "src.segmentation.train", "--arch", "unet", "--epochs", a.seg_epochs]),
        ("deeplab", "DeepLabV3+", ["-m", "src.segmentation.train", "--arch", "deeplabv3plus", "--epochs", a.seg_epochs]),
    ]
    if a.yolo_data:
        steps.append(("yolo11", "YOLO11 detection", ["train_yolo.py", "--task", "det", "--data", a.yolo_data]))
    if a.yolo_seg_data:
        steps.append(("yolo11seg", "YOLO11-Seg", ["train_yolo.py", "--task", "seg", "--data", a.yolo_seg_data]))
    steps.append(("compare", "Model Arena comparison", ["compare_models.py", "--holdout-only"]))
    res = {k: run(t, c) for k, t, c in steps if k not in a.skip}
    print("\nSUMMARY:", res)
