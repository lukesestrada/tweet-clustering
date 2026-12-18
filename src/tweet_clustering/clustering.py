"""k-means on normalised embeddings, choice of k, and representative tweets per cluster."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SILHOUETTE_SAMPLE = 5000  # silhouette is O(n^2); subsample above this size


@dataclass
class ClusterFit:
    k: int
    labels: np.ndarray
    centroids: np.ndarray
    inertia: float


def fit_kmeans(x: np.ndarray, k: int, seed: int = 42, n_init: int = 10) -> ClusterFit:
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(x)
    return ClusterFit(k, km.labels_.copy(), km.cluster_centers_.copy(), float(km.inertia_))


def silhouette(x: np.ndarray, labels: np.ndarray, seed: int = 42) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    sample = SILHOUETTE_SAMPLE if len(x) > SILHOUETTE_SAMPLE else None
    return float(
        silhouette_score(x, labels, metric="cosine", sample_size=sample, random_state=seed)
    )


def sweep_k(x: np.ndarray, ks: range | list[int], seed: int = 42, n_init: int = 10) -> pd.DataFrame:
    """Inertia (for the elbow plot) and cosine silhouette for each k."""
    rows = []
    for k in ks:
        if k >= len(x):
            break
        fit = fit_kmeans(x, k, seed=seed, n_init=n_init)
        rows.append({"k": k, "inertia": fit.inertia, "silhouette": silhouette(x, fit.labels, seed)})
    return pd.DataFrame(rows)


def choose_k(sweep: pd.DataFrame) -> int:
    """Pick k with the highest silhouette. Elbows on these embeddings were rarely visible in the
    original project, so a criterion that can be computed beats reading the plot by eye."""
    return int(sweep.loc[sweep["silhouette"].idxmax(), "k"])


def default_k_range(n: int, k_max: int = 15) -> range:
    return range(2, max(3, min(k_max, n // 10) + 1))


def central_indices(
    x: np.ndarray, labels: np.ndarray, centroid: np.ndarray, cluster: int
) -> np.ndarray:
    """Indices of a cluster's members, closest to the centroid (cosine) first."""
    members = np.flatnonzero(labels == cluster)
    c = centroid / max(np.linalg.norm(centroid), 1e-12)
    sims = x[members] @ c
    return members[np.argsort(-sims)]
