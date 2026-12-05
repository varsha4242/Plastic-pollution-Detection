"""'PLASTIC FEATURES' box of the architecture: turns one analysed image into
the numeric feature vector consumed by K-Means, DBSCAN, RF/XGBoost and the
dashboard.  Every value is derived from the model output -- nothing invented."""
from typing import Dict

import numpy as np


def extract_features(analysis) -> Dict[str, float]:
    objs = analysis.objects
    areas = np.array([max(0.0, (o.box_xyxy[2] - o.box_xyxy[0]) * (o.box_xyxy[3] - o.box_xyxy[1])) for o in objs]) \
        if objs else np.array([])
    cx = np.array([(o.box_xyxy[0] + o.box_xyxy[2]) / 2 for o in objs]) if objs else np.array([])
    cy = np.array([(o.box_xyxy[1] + o.box_xyxy[3]) / 2 for o in objs]) if objs else np.array([])
    w, h = analysis.image_size if analysis.image_size else (1, 1)
    # 0 = all objects piled in one spot, ~0.29 = uniformly spread across the frame
    dispersion = float(np.sqrt((np.var(cx / w) + np.var(cy / h)) / 2)) if len(objs) > 1 else 0.0
    return {
        "plastic_count": float(analysis.object_count),
        "plastic_coverage_percent": float(analysis.plastic_coverage_percent),
        "average_confidence": float(analysis.average_confidence),
        "density_per_mpx": float(analysis.density_per_mpx),
        "mean_object_area_px": float(areas.mean()) if areas.size else 0.0,
        "max_object_area_px": float(areas.max()) if areas.size else 0.0,
        "spatial_dispersion": round(dispersion, 4),
        "n_material_classified": float(sum(analysis.material_mix.values())),
    }
