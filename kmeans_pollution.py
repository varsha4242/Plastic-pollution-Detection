"""
K-Means pollution-level grouping.

K is NOT hard-coded arbitrarily: `choose_k()` scans a candidate range and
picks the K that maximizes silhouette score (elbow/inertia curve is also
returned so it can be plotted in the dashboard's Analytics tab).

Features used (all derived from real detector output, no invented fields):
    plastic_count, plastic_coverage_percent, average_confidence
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.config import KMEANS_MODEL_PATH, RANDOM_SEED

FEATURE_COLUMNS = ["plastic_count", "plastic_coverage_percent", "average_confidence"]


def choose_k(X_scaled: np.ndarray, k_min=2, k_max=6):
    scores, inertias = {}, {}
    n = X_scaled.shape[0]
    k_max = min(k_max, max(k_min, n - 1))
    for k in range(k_min, k_max + 1):
        if k >= n:
            continue
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias[k] = km.inertia_
        if len(set(labels)) > 1:
            scores[k] = silhouette_score(X_scaled, labels)
    if not scores:
        return k_min, inertias, scores
    best_k = max(scores, key=scores.get)
    return best_k, inertias, scores


LEVEL_ORDER = ["Low", "Moderate", "High", "Critical"]


def fit_pollution_clusters(df: pd.DataFrame, k_min=2, k_max=4):
    X = df[FEATURE_COLUMNS].fillna(0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, inertias, sil_scores = choose_k(X_scaled, k_min=k_min, k_max=k_max)
    km = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=10)
    raw_labels = km.fit_predict(X_scaled)

    # Order clusters by mean coverage so label "Critical" always means the
    # worst cluster, regardless of KMeans' arbitrary internal label order.
    df = df.copy()
    df["_raw_cluster"] = raw_labels
    cluster_severity = df.groupby("_raw_cluster")["plastic_coverage_percent"].mean().sort_values()
    rank_map = {cluster_id: rank for rank, cluster_id in enumerate(cluster_severity.index)}
    n_levels = min(len(rank_map), len(LEVEL_ORDER))
    level_names = LEVEL_ORDER[-n_levels:]

    def to_level(cluster_id):
        rank = rank_map[cluster_id]
        # spread ranks across available level names
        idx = int(round(rank * (n_levels - 1) / max(len(rank_map) - 1, 1)))
        return level_names[idx]

    df["pollution_cluster"] = df["_raw_cluster"].apply(to_level)
    df = df.drop(columns=["_raw_cluster"])

    centroids = scaler.inverse_transform(km.cluster_centers_)
    meta = {"best_k": best_k, "inertias": inertias, "silhouette_scores": sil_scores,
            "centroids": [dict(zip(FEATURE_COLUMNS, map(float, c))) for c in centroids],
            "n_samples": int(len(df))}

    os.makedirs(os.path.dirname(KMEANS_MODEL_PATH), exist_ok=True)
    joblib.dump({"kmeans": km, "scaler": scaler, "k": best_k,
                 "inertias": inertias, "silhouette_scores": sil_scores}, KMEANS_MODEL_PATH)

    return df, meta


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    demo = pd.DataFrame({
        "image_id": [f"img_{i}" for i in range(20)],
        "plastic_count": rng.integers(0, 35, 20),
        "plastic_coverage_percent": rng.uniform(0, 18, 20),
        "average_confidence": rng.uniform(55, 98, 20),
    })
    labeled, meta = fit_pollution_clusters(demo)
    print(labeled[["image_id", "plastic_count", "plastic_coverage_percent", "pollution_cluster"]])
    print("\nCluster selection meta:", meta)
