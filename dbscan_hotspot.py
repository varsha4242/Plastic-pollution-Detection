"""
DBSCAN-based pollution hotspot detection.

Neither dataset provided to this project contains real GPS metadata (the
ReWater DJI images were checked for EXIF GPSInfo -- none present). This
module therefore runs in one of two explicit modes:

  REAL MODE:       you pass real (lat, lon) per detection record.
  SIMULATION MODE: no coordinates given -> synthetic coordinates are
                    generated in a small bounding box around a chosen
                    center point, purely so the hotspot/route pipeline can
                    be demonstrated end-to-end. Every output row is tagged
                    "simulated": true so it can never be mistaken for a
                    real-world result.

When real drone GPS logs become available, feed them into
`detect_hotspots(records, simulate=False)` and nothing else needs to
change downstream (clustering / risk / route all consume the same schema).
"""
import sys
import os
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.config import RANDOM_SEED


def simulate_coordinates(n_records: int, center=(12.9716, 77.5946), spread_km=1.5, seed=RANDOM_SEED):
    """(kept for back-compat) bulk synthetic coordinates. Prefer
    geo.simulated_coordinate(key) -- it does not shift when records are added."""
    rng = np.random.default_rng(seed)
    deg_spread = spread_km / 111.0
    lats = center[0] + rng.normal(0, deg_spread / 2, n_records)
    lons = center[1] + rng.normal(0, deg_spread / 2, n_records)
    return lats, lons


def suggest_eps_km(coords_deg: np.ndarray, k: int = 3, floor_km: float = 0.05) -> float:
    """Data-driven DBSCAN radius: sorted k-nearest-neighbour distances, take
    the point of maximum curvature (knee). Falls back to the median."""
    n = len(coords_deg)
    if n <= k:
        return 0.6
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine").fit(np.radians(coords_deg))
    d = np.sort(nn.kneighbors(np.radians(coords_deg))[0][:, -1]) * 6371.0088
    x = np.linspace(0, 1, len(d))
    span = d.max() - d.min()
    if span < 1e-9:
        return max(float(d.max()), floor_km)
    y = (d - d.min()) / span
    knee = int(np.argmax(x - y))                       # distance of the curve below the diagonal
    return max(float(d[knee]), floor_km)


def detect_hotspots(records: pd.DataFrame, simulate: bool = True,
                    eps_km: float = 0.6, min_samples: int = 2,
                    center=(12.9716, 77.5946), weighted: bool = False,
                    force_simulate: bool = False) -> pd.DataFrame:
    """
    records: DataFrame with at least ['image_id', 'plastic_count',
    'plastic_coverage_percent', 'confidence'] and optionally
    ['latitude', 'longitude'] (rows with real GPS keep it).

    simulate=True fills ONLY the rows that lack coordinates with stable
    synthetic ones (flagged simulated=True). force_simulate=True overrides real
    coordinates too (old v1 behaviour). weighted=True passes plastic_count as
    DBSCAN sample_weight, so a single very polluted frame can be a core point
    on its own (min_samples then means "total plastic objects", not "images").

    Adds: latitude, longitude, simulated, hotspot_id, is_hotspot.
    """
    from src.hotspot.geo import simulated_coordinate
    df = records.copy().reset_index(drop=True)
    if "latitude" not in df.columns:
        df["latitude"] = np.nan
    if "longitude" not in df.columns:
        df["longitude"] = np.nan
    has_real = df["latitude"].notna() & df["longitude"].notna() & (not force_simulate)
    df["simulated"] = ~has_real
    if df["simulated"].any():
        if not simulate and not force_simulate:
            raise ValueError("Some rows have no GPS and simulate=False.")
        for i in df.index[df["simulated"]]:
            key = df.at[i, "image_id"] if "image_id" in df.columns else i
            df.at[i, "latitude"], df.at[i, "longitude"] = simulated_coordinate(key, center)

    coords = np.radians(df[["latitude", "longitude"]].values.astype(float))
    kms_per_radian = 6371.0088
    db = DBSCAN(eps=eps_km / kms_per_radian, min_samples=min_samples, metric="haversine")
    if weighted and "plastic_count" in df.columns:
        w = df["plastic_count"].clip(lower=1).astype(float).values
        labels = db.fit_predict(coords, sample_weight=w)
    else:
        labels = db.fit_predict(coords)

    df["hotspot_id"] = labels
    df["is_hotspot"] = df["hotspot_id"] != -1
    return df


def summarize_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates per-hotspot stats. Adds a severity_score and a convex-hull
    ring (list of [lat, lon]) so the dashboard can draw the hotspot area."""
    hotspot_rows = df[df["is_hotspot"]]
    cols = ["hotspot_id", "n_detections", "total_plastic_count", "avg_coverage_percent",
            "density_label", "simulated", "latitude", "longitude", "hotspot_label", "severity_score", "hull"]
    if hotspot_rows.empty:
        return pd.DataFrame(columns=cols)

    summary = hotspot_rows.groupby("hotspot_id").agg(
        n_detections=("hotspot_id", "count"),
        total_plastic_count=("plastic_count", "sum"),
        avg_coverage_percent=("plastic_coverage_percent", "mean"),
        simulated=("simulated", "any"),
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
    ).reset_index()

    def density_label(n):
        if n >= 6:
            return "Critical"
        if n >= 4:
            return "High"
        if n >= 2:
            return "Medium"
        return "Low"

    summary["density_label"] = summary["n_detections"].apply(density_label)
    summary["severity_score"] = (summary["total_plastic_count"] * (1 + summary["avg_coverage_percent"] / 10)).round(1)
    summary = summary.sort_values("severity_score", ascending=False).reset_index(drop=True)
    summary["hotspot_label"] = ["HOTSPOT #" + str(i + 1) for i in summary.index]

    def hull(hid):
        pts = hotspot_rows[hotspot_rows["hotspot_id"] == hid][["latitude", "longitude"]].values
        if len(pts) < 3:
            return [list(p) for p in pts]
        try:
            from scipy.spatial import ConvexHull
            return [list(pts[i]) for i in ConvexHull(pts).vertices]
        except Exception:
            return [list(p) for p in pts]

    summary["hull"] = summary["hotspot_id"].apply(hull)
    return summary


if __name__ == "__main__":
    demo = pd.DataFrame({
        "image_id": [f"img_{i}" for i in range(12)],
        "plastic_count": np.random.randint(1, 30, 12),
        "plastic_coverage_percent": np.random.uniform(0.5, 15, 12),
        "confidence": np.random.uniform(0.6, 0.98, 12),
    })
    result = detect_hotspots(demo, simulate=True)
    print(result)
    print("\nHotspot summary:")
    print(summarize_hotspots(result))
