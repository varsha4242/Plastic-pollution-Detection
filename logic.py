"""Dashboard logic that needs no Streamlit (so it can be unit-tested)."""
import hashlib
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.hotspot.dbscan_hotspot import detect_hotspots, summarize_hotspots
from src.hotspot.geo import simulated_coordinate
from src.pipeline.analyze_image import pollution_level_from_coverage
from src.utils.config import DEFAULT_BASE_STATION

LEVEL_COLOR = {"LOW": "#22c55e", "MODERATE": "#eab308", "MEDIUM": "#eab308", "HIGH": "#f97316", "CRITICAL": "#ef4444"}
LEVEL_ORDER = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "MEDIUM": 2, "LOW": 3}
ACTIONS = {
    "CRITICAL": "Dispatch a cleanup crew now and re-survey within 48 h.",
    "HIGH": "Schedule cleanup this week; add to the next drone patrol.",
}


def file_key(data: bytes, settings: tuple) -> str:
    return hashlib.sha1(data + repr(settings).encode()).hexdigest()[:16]


def view_at_conf(analysis, conf: float):
    """Re-threshold a stored analysis WITHOUT re-running any network.
    Returns (detection_result, seg_result_or_None, objects)."""
    det = analysis.raw_detection.filter(conf)
    keep = [i for i, d in enumerate(analysis.raw_detection.detections) if d.confidence >= conf]
    objs = [analysis.objects[i] for i in keep]
    seg = analysis.raw_segmentation.filter(conf) if analysis.raw_segmentation is not None else None
    return det, seg, objs


def record_from_analysis(analysis, conf: float, name: str, gps_manual: Optional[tuple] = None) -> Dict:
    det, seg, objs = view_at_conf(analysis, conf)
    cov = (seg or det).coverage_percent()
    mix: Dict[str, int] = {}
    for o in objs:
        if o.material_class:
            mix[o.material_class] = mix.get(o.material_class, 0) + 1
    if gps_manual:
        gps, src = gps_manual, "manual"
    elif analysis.gps:
        gps, src = analysis.gps, "exif"
    else:
        gps, src = None, "simulated"
    return {
        "image_id": name, "image_name": name, "timestamp": datetime.now().isoformat(timespec="seconds"),
        "environment": analysis.environment, "object_count": det.count,
        "average_confidence": round(det.average_confidence * 100, 1),
        "plastic_coverage_percent": cov, "pollution_level": pollution_level_from_coverage(cov),
        "density_per_mpx": det.density_per_mpx(), "coverage_source": analysis.coverage_source,
        "model": analysis.model_name, "segmenter": analysis.segmenter_name, "tiled": analysis.tiled,
        "latency_ms": analysis.inference_ms, "material_mix": mix,
        "latitude": gps[0] if gps else None, "longitude": gps[1] if gps else None, "gps_source": src,
        "conf_used": conf, "risk_level": None, "risk_conf": None, "risk_model": None,
    }


def hotspot_frame(history: List[Dict], eps_km: float, min_samples: int, weighted: bool, center=DEFAULT_BASE_STATION):
    """DBSCAN over all analysed images. Rows without GPS get stable simulated points (flagged)."""
    df = pd.DataFrame(history).rename(columns={"object_count": "plastic_count"})
    df["confidence"] = df["average_confidence"]
    located = detect_hotspots(df, simulate=True, eps_km=eps_km, min_samples=min_samples, center=center, weighted=weighted)
    return located, summarize_hotspots(located)


def attach_risk(history: List[Dict], located: Optional[pd.DataFrame] = None):
    """Runs the (prototype) risk model on every record. is_hotspot comes from DBSCAN when available."""
    from src.risk.risk_model import predict_risk
    hs = dict(zip(located["image_id"], located["is_hotspot"])) if located is not None else {}
    for r in history:
        is_hot = bool(hs.get(r["image_id"], r["object_count"] >= 10 or r["plastic_coverage_percent"] >= 6.0))
        try:
            p = predict_risk({"plastic_count": r["object_count"], "plastic_coverage_percent": r["plastic_coverage_percent"],
                              "average_confidence": r["average_confidence"], "is_hotspot": is_hot,
                              "domain_is_water": r["environment"] == "WATER"})
            r.update(risk_level=p["risk_level"], risk_conf=p["confidence"], risk_model=p["model"], is_hotspot=is_hot)
        except Exception:
            r.update(risk_level=None, is_hotspot=is_hot)
    return history


def alerts_from(history: List[Dict]) -> List[Dict]:
    out = []
    for r in history:
        lvls = {r["pollution_level"], (r.get("risk_level") or "LOW")}
        worst = min(lvls, key=lambda x: LEVEL_ORDER.get(x, 9))
        if worst in ("HIGH", "CRITICAL"):
            out.append({**r, "severity": worst, "action": ACTIONS[worst]})
    return sorted(out, key=lambda a: (LEVEL_ORDER[a["severity"]], -a["object_count"]))


def hotspots_geojson(summary: pd.DataFrame) -> dict:
    feats = []
    for _, h in summary.iterrows():
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [h["longitude"], h["latitude"]]},
                      "properties": {"label": h["hotspot_label"], "plastic": int(h["total_plastic_count"]),
                                     "images": int(h["n_detections"]), "density": h["density_label"],
                                     "severity_score": float(h["severity_score"]), "simulated": bool(h["simulated"])}})
    return {"type": "FeatureCollection", "features": feats}
