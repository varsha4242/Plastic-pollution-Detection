# Plastic Pollution: Detection · Segmentation · Hotspots · Risk · Routes  (v2)

Drone image → detect / segment plastic → features → K-Means · DBSCAN · RF/XGBoost → A\* + Genetic route → dashboard.

```
DRONE IMAGE → preprocess → [YOLOv8m | YOLO11] detection ─┐
                         → [YOLO11-Seg | U-Net | DeepLabV3+] segmentation ─┤
                                                                            ▼
                    PLASTIC FEATURES (count · area · confidence · density · material)
                                  ▼
            K-Means (pollution groups) · DBSCAN (hotspots) · RF/XGBoost (risk)
                                  ▼
                        A* (no-fly aware) + Genetic route
                                  ▼
                             DASHBOARD
```
The models are **alternatives you compare** (Model Arena), not a serial chain.

## 1. Status: what is real, what needs your data

| Component | Status |
|---|---|
| YOLOv8m detector | ✅ shipped, works. Measured on 15 val images (= **5 unique scenes**): P 0.955 / R 0.905 / mAP50 0.956 — indicative only |
| **Tiled inference** | ✅ new. Fixes the resolution mismatch (model trained on 640 px, objects ≈14 px; a 4000×3000 frame squeezed to 640 makes them ≈2 px). Tested |
| YOLO11 / YOLO11-Seg | 🟡 code ready (`train_yolo.py`); **needs a labelled training set** – the ReWater zip has no train images |
| U-Net / DeepLabV3+ | 🟡 code ready; trains on **pseudo-masks** (below); needs real masks for a trustworthy model |
| Material classifier | 🟡 shipped weights = 1 epoch, ~31 %. Retrain (`--grouped`). Only ground-level close-ups were used to train it |
| K-Means / DBSCAN | ✅ improved (centroids, weighted DBSCAN, auto-ε, stable coordinates, hull polygons) |
| Real GPS | ✅ read from EXIF (verified on your `DJI_0023.jpg`); manual GPS in sidebar; otherwise flagged *simulated* |
| RF / XGBoost | ✅ XGBoost was **not corrupted** – `xgboost` just wasn't installed. Both load; the best model is used, RF only as a reported fallback |
| A\* / Genetic | ✅ no-fly zones, path smoothing, 2-opt, urgency weighting, range check. Tested vs brute-force optimum |
| Dashboard | ✅ rebuilt (6 tabs, live confidence slider, reveal slider, map with no-fly editor, Model Arena) |

## 2. What limits accuracy (please read)

1. **Detector data.** You have 5 unique labelled scenes. No training trick turns that into a robust detector; the 0.956 mAP50 is measured on a tiny, near-duplicate set. Get the *full* ReWater export from Roboflow (train/valid/test) and run `train_yolo.py --task det`. More varied scenes → real gains.
2. **Segmentation labels.** No masks exist. `pseudo_masks.py` refines boxes into masks (GrabCut / colour-ring Otsu). On your images it is good for high-contrast items on open water and poor for plastic tangled in vegetation (~42 % of objects fell back to an ellipse). A U-Net trained on these can at best imitate that heuristic. Hand-correct a subset (CVAT / Label Studio / Roboflow), or use a public drone-litter polygon dataset (e.g. UAVVaste, TACO – check licences).
3. **Classifier leakage.** All 6 test videos and all 15 val videos also appear in train; adjacent frames are near-identical, so the provided-split accuracy is inflated. `--grouped` holds out whole videos. `glass` and `take_away_container` each come from a single video and cannot be honestly tested.
4. **Risk labels are synthetic.** The model re-learns a hand-written rule, so ~93 % accuracy says nothing about real-world risk. Train with `--labels-csv` on real incident data.

## 3. Setup (Windows / PowerShell, GTX 1650)
```powershell
python -m venv venv; venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # from pytorch.org
pip install -r requirements.txt
```

## 4. Run
```powershell
python train_all.py                    # classifier(grouped) → risk → pseudo-masks → U-Net → DeepLabV3+ → compare
python train_all.py --yolo-data D\data.yaml --yolo-seg-data S\data.yaml   # + YOLO11 / YOLO11-Seg
streamlit run dashboard/app.py         # dashboard (sidebar: "Load samples" for a one-click demo)
python predict.py img.jpg --detector yolov8m --segmenter unet
python compare_models.py --holdout-only    # feeds Model Arena
pytest tests -q
```
Individual steps: `train_classifier.py --epochs 25 --grouped`, `train_risk_model.py [--labels-csv f.csv]`,
`python -m src.segmentation.pseudo_masks`, `python -m src.segmentation.train --arch unet|deeplabv3plus`,
`train_yolo.py --task det|seg --data … [--from-pseudo]`.

## 5. Dashboard tour
Mission Control (KPIs + live pipeline) · Detect & Segment (multi-upload, confidence slider re-filters instantly without re-inference, original↔AI reveal, box/mask/label/heat layers, object zoom, material donut, risk gauge) · Hotspots & Routes (DBSCAN ε/min-samples/weighting, heatmap, hull polygons, no-fly zone table, animated GA/A\* route, convergence curve, GeoJSON export) · Analytics (3-D K-Means, K selection, feature importance) · Model Arena (zoo status + same-metric comparison) · Alerts (+CSV export).

## 6. Verified vs. not verified in the build environment
Verified by tests (36 pass): tiling + cross-tile merge, mask utilities, pseudo-masks and leak-free split on your real labels, EXIF GPS on a real photo, full `analyze_image` on your 4000×3000 photos with a stand-in model, route/DBSCAN/K-Means/risk (incl. XGBoost-missing fallback), dashboard rendering of all tabs.
**Not run** (no PyTorch/GPU there): real YOLO inference through the new wrapper, YOLO11/U-Net/DeepLabV3+ training, classifier training. That code is written to the documented APIs but unexecuted — run `pytest` and one short `train_all.py --seg-epochs 2` first and report any error.
