import numpy as np

from tweet_clustering.embeddings import l2_normalize
from tweet_clustering.evaluation import (
    external_agreement,
    gaussian_null,
    placebo_test,
    split_half_replication,
    summary_faithfulness,
    tfidf_vectors,
)


def test_external_agreement_perfect(blobs):
    _, y = blobs
    assert external_agreement(y, (y + 1) % 3) == {"ari": 1.0, "nmi": 1.0}


def test_gaussian_null_matches_shape_and_is_unit_norm(blobs):
    x, _ = blobs
    null = gaussian_null(x, np.random.default_rng(0))
    assert null.shape == x.shape
    assert np.allclose(np.linalg.norm(null, axis=1), 1, atol=1e-5)


def test_placebo_detects_real_clusters(blobs):
    x, _ = blobs
    result = placebo_test(x, range(2, 6), n_null=19)
    assert result.observed_k == 3
    assert result.p_value == 1 / 20


def test_placebo_does_not_fire_on_structureless_data():
    rng = np.random.default_rng(1)
    x = l2_normalize(rng.normal(size=(90, 8)) * np.linspace(1, 3, 8))
    assert placebo_test(x, range(2, 6), n_null=19).p_value > 0.05


def test_split_half_replication_high_for_blobs(blobs):
    x, _ = blobs
    assert split_half_replication(x, 3, n_rep=5)["mean"] > 0.95


def test_summary_faithfulness_flags_swapped_summary():
    centroids = np.eye(3, 4)
    summaries = np.array([[1, 0.1, 0, 0], [0.1, 1, 0, 0], [1, 0, 0.2, 0]], dtype=float)
    f = summary_faithfulness(summaries, centroids)
    assert f.per_cluster_correct == [True, True, False]
    assert f.per_cluster_margin[2] < 0
    assert f.chance == 1 / 3


def test_tfidf_vectors_small_corpus():
    v = tfidf_vectors(["red apple pie", "green apple tart", "blue sky today", "grey sky rain"])
    assert v.shape[0] == 4
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
