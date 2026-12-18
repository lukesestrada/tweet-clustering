import numpy as np

from tweet_clustering.clustering import central_indices, choose_k, fit_kmeans, sweep_k


def test_silhouette_picks_true_k(blobs):
    x, _ = blobs
    sweep = sweep_k(x, range(2, 8))
    assert choose_k(sweep) == 3


def test_central_indices_sorted_by_similarity(blobs):
    x, _ = blobs
    fit = fit_kmeans(x, 3)
    ranked = central_indices(x, fit.labels, fit.centroids[0], 0)
    sims = x[ranked] @ (fit.centroids[0] / np.linalg.norm(fit.centroids[0]))
    assert set(ranked) == set(np.flatnonzero(fit.labels == 0))
    assert np.all(np.diff(sims) <= 1e-9)
