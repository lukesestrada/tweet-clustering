"""Evaluation: is a clustering real structure, and is a summary faithful to its cluster?

The original project judged clusters by eye. These checks replace that with numbers that have
a baseline or a null distribution to compare against:

* ``external_agreement``: ARI / NMI against known labels (synthetic set only).
* ``placebo_test``: real best-silhouette vs the best silhouette on placebo data with the same
  mean and covariance but no clusters. The null picks its own best k over the same k range,
  so choosing k by silhouette doesn't inflate the result.
* ``bootstrap_stability`` and ``split_half_replication``: do the clusters come back on
  resampled or held-out data?
* ``tfidf_vectors``: a bag-of-words baseline to run the same checks on.
* ``summary_faithfulness``: does each summary embed closer to its own centroid than to the
  others? Chance is 1/k.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .clustering import fit_kmeans, sweep_k
from .embeddings import l2_normalize


def external_agreement(true_labels, pred_labels) -> dict[str, float]:
    return {
        "ari": float(adjusted_rand_score(true_labels, pred_labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, pred_labels)),
    }


def gaussian_null(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A placebo dataset: Gaussian with the same mean and covariance as ``x`` (so the same
    anisotropy that embeddings always have), no cluster structure, projected back onto the
    unit sphere like the real vectors."""
    mu = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    g = rng.standard_normal((x.shape[0], len(s)))
    return l2_normalize(mu + (g * (s / np.sqrt(x.shape[0]))) @ vt)


@dataclass
class PlaceboResult:
    observed: float
    observed_k: int
    null_mean: float
    null_q95: float
    p_value: float
    n_null: int

    def to_dict(self) -> dict:
        return asdict(self)


def placebo_test(
    x: np.ndarray, ks, n_null: int = 99, seed: int = 42, n_init: int = 5
) -> PlaceboResult:
    """One-sided permutation-style test: p = (1 + #{null >= observed}) / (1 + n_null)."""
    real = sweep_k(x, ks, seed=seed, n_init=n_init)
    best = real.loc[real["silhouette"].idxmax()]
    rng = np.random.default_rng(seed)
    nulls = np.array(
        [
            sweep_k(gaussian_null(x, rng), ks, seed=seed, n_init=n_init)["silhouette"].max()
            for _ in range(n_null)
        ]
    )
    observed = float(best["silhouette"])
    return PlaceboResult(
        observed=observed,
        observed_k=int(best["k"]),
        null_mean=float(nulls.mean()),
        null_q95=float(np.quantile(nulls, 0.95)),
        p_value=float((1 + np.sum(nulls >= observed)) / (1 + n_null)),
        n_null=n_null,
    )


def bootstrap_stability(
    x: np.ndarray, k: int, n_boot: int = 20, frac: float = 0.8, seed: int = 42
) -> dict[str, float]:
    """Mean/sd ARI between the full-data clustering and clusterings refit on 80% subsamples
    (compared on the subsampled points)."""
    reference = fit_kmeans(x, k, seed=seed).labels
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(x), size=int(frac * len(x)), replace=False)
        refit = fit_kmeans(x[idx], k, seed=seed + b + 1).labels
        scores.append(adjusted_rand_score(reference[idx], refit))
    return {"mean": float(np.mean(scores)), "sd": float(np.std(scores)), "n": n_boot}


def split_half_replication(
    x: np.ndarray, k: int, n_rep: int = 20, holdout_frac: float = 0.2, seed: int = 42
) -> dict[str, float]:
    """Out-of-sample check. Hold out 20% of tweets, fit k-means separately on the two disjoint
    halves of the rest, label the held-out tweets with each model, and compare the two
    labellings (ARI). Real topics should give the same partition from independent data."""
    rng = np.random.default_rng(seed)
    scores = []
    for r in range(n_rep):
        perm = rng.permutation(len(x))
        n_hold = int(holdout_frac * len(x))
        hold, rest = perm[:n_hold], perm[n_hold:]
        a, b = rest[: len(rest) // 2], rest[len(rest) // 2 :]
        km_a = KMeans(n_clusters=k, random_state=seed + r, n_init=10).fit(x[a])
        km_b = KMeans(n_clusters=k, random_state=seed + r + 1000, n_init=10).fit(x[b])
        scores.append(adjusted_rand_score(km_a.predict(x[hold]), km_b.predict(x[hold])))
    return {"mean": float(np.mean(scores)), "sd": float(np.std(scores)), "n": n_rep}


def tfidf_vectors(texts: list[str], n_components: int = 100) -> np.ndarray:
    """TF-IDF -> truncated SVD (LSA) -> unit vectors: the bag-of-words baseline."""
    tfidf = TfidfVectorizer(
        stop_words="english", sublinear_tf=True, min_df=2 if len(texts) >= 200 else 1
    ).fit_transform(texts)
    n = min(n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    return l2_normalize(TruncatedSVD(n_components=n, random_state=0).fit_transform(tfidf))


@dataclass
class FaithfulnessResult:
    accuracy: float
    chance: float
    p_value: float
    mean_margin: float
    per_cluster_correct: list[bool]
    per_cluster_margin: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def summary_faithfulness(summary_vectors: np.ndarray, centroids: np.ndarray) -> FaithfulnessResult:
    """Retrieval check for LLM summaries. Summary i passes if its embedding is closer (cosine)
    to centroid i than to any other centroid. The margin is own similarity minus the best other
    similarity, so a negative margin flags a summary that describes some other cluster better
    than its own. The p-value is a one-sided binomial test against chance (1/k)."""
    s = l2_normalize(summary_vectors)
    c = l2_normalize(centroids)
    sims = s @ c.T
    k = len(c)
    own = np.diag(sims)
    masked = sims.copy()
    np.fill_diagonal(masked, -np.inf)
    margins = own - masked.max(axis=1)
    correct = margins > 0
    p = binomtest(int(correct.sum()), k, 1 / k, alternative="greater").pvalue
    return FaithfulnessResult(
        accuracy=float(correct.mean()),
        chance=1 / k,
        p_value=float(p),
        mean_margin=float(margins.mean()),
        per_cluster_correct=correct.tolist(),
        per_cluster_margin=margins.round(4).tolist(),
    )
