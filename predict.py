"""
CLI: run the full analysis pipeline on a single image and print/save the
result -- this is the non-dashboard equivalent of the "Image Detection"
dashboard page.

Usage:
    python predict.py path/to/drone_image.jpg --environment WATER

Output:
    - JSON analysis printed to stdout
    - Annotated image saved to outputs/detections/<name>_detected.jpg
    - If a risk model has been trained (train_risk_model.py), risk level
      is included in the output too.
"""
import argparse
import json
import os

from src.pipeline.analyze_image import analyze_image
from src.risk.risk_model import predict_risk, RISK_MODEL_RF_PATH, RISK_MODEL_XGB_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a drone image (.jpg/.png)")
    parser.add_argument("--environment", default="WATER", choices=["LAND", "WATER"])
    parser.add_argument("--detector", default="yolov8m", help="yolov8m | yolo11 | yolo11seg")
    parser.add_argument("--segmenter", default=None, help="yolo11seg | unet | deeplabv3plus (true pixel coverage)")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--tiling", default="auto", choices=["auto", "on", "off"])
    args = parser.parse_args()

    if not os.path.exists(args.image):
        raise FileNotFoundError(args.image)

    from src.detection import model_zoo
    analysis = analyze_image(args.image, environment=args.environment, detector=model_zoo.load(args.detector),
                             segmenter=model_zoo.load(args.segmenter) if args.segmenter else None,
                             conf=args.conf, tiling=args.tiling)
    result = analysis.to_dict()

    is_hotspot_demo = analysis.object_count >= 10 or analysis.plastic_coverage_percent >= 6.0
    result["hotspot_demo"] = is_hotspot_demo

    if os.path.exists(RISK_MODEL_RF_PATH) or os.path.exists(RISK_MODEL_XGB_PATH):
        risk = predict_risk({
            "plastic_count": analysis.object_count,
            "plastic_coverage_percent": analysis.plastic_coverage_percent,
            "average_confidence": analysis.average_confidence,
            "is_hotspot": is_hotspot_demo,
            "domain_is_water": args.environment == "WATER",
        })
        result["risk"] = risk
    else:
        result["risk"] = {"error": "Risk model not trained. Run: python train_risk_model.py"}

    print(json.dumps(result, indent=2, default=str))
    print(f"\nAnnotated image saved to: {analysis.annotated_image_path}")


if __name__ == "__main__":
    main()
