"""
Model evaluation.

Usage:
    python evaluate.py

Evaluates:
  1. The YOLO plastic detector against data/raw/water_detection/valid
     (the 15 real labeled images that shipped with ReWater-hackathon.zip),
     computing precision/recall/mAP50 via Ultralytics' own validator.
  2. The material classifier against data/raw/classification/test
     (70 held-out images across 5 classes), computing accuracy, per-class
     precision/recall/F1, and a confusion matrix.

Results are written to outputs/reports/evaluation_report.json
"""
import json
import os

from src.utils.config import (
    WATER_YOLO_WEIGHTS, CLASSIFICATION_RAW_DIR, CLASSIFIER_WEIGHTS,
    CLASSIFIER_LABELS_FILE, IMG_SIZE, REPORTS_DIR,
    RAW_DIR,
)


def evaluate_detector():
    from ultralytics import YOLO

    data_yaml = os.path.join(RAW_DIR, "water_detection", "data.yaml")
    if not os.path.exists(data_yaml):
        return {"error": f"data.yaml not found at {data_yaml}"}

    model = YOLO(WATER_YOLO_WEIGHTS)
    metrics = model.val(data=data_yaml, split="val", verbose=False)

    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "note": "Evaluated on the 15 labeled images shipped in ReWater-hackathon.zip/valid. "
                "Small sample size -- treat as indicative, not statistically robust.",
    }


def evaluate_classifier():
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from sklearn.metrics import classification_report, confusion_matrix
    from src.classification.model import load_classifier, get_transforms

    if not os.path.exists(CLASSIFIER_WEIGHTS):
        return {"error": "Classifier not trained. Run: python train_classifier.py"}

    with open(CLASSIFIER_LABELS_FILE) as f:
        classes = json.load(f)["classes"]

    test_dir = os.path.join(CLASSIFICATION_RAW_DIR, "test")
    test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(IMG_SIZE, train=False))
    loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_classifier(CLASSIFIER_WEIGHTS, num_classes=len(classes), device=device)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    report = classification_report(all_labels, all_preds, target_names=test_ds.classes,
                                    output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    return {"classification_report": report, "confusion_matrix": cm, "classes": test_ds.classes}


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    results = {}

    print("[1/2] Evaluating YOLO plastic detector on ReWater valid split...")
    try:
        results["detector"] = evaluate_detector()
    except Exception as e:
        results["detector"] = {"error": str(e)}

    print("[2/2] Evaluating material classifier on test split...")
    try:
        results["classifier"] = evaluate_classifier()
    except Exception as e:
        results["classifier"] = {"error": str(e)}

    out_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
