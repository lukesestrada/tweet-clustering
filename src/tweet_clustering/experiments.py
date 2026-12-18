"""The evaluations in docs/eval_plan.md, as functions that return plain dicts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .clustering import choose_k, fit_kmeans, sweep_k
from .embeddings import Embedder
from .evaluation import (
    bootstrap_stability,
    external_agreement,
    gaussian_null,
    placebo_test,
    split_half_replication,
    tfidf_vectors,
)
from .frozen_topics import TOPICS, eval_set_hash
from .llm import ChatModel
from .pipeline import run
from .synthetic import load_synthetic
from .topic_filter import filter_by_regex

K_RANGE = range(2, 11)
ALPHA = 0.05


def synthetic_eval(embedder: Embedder, n_null: int = 99, seed: int = 42) -> dict:
    df = load_synthetic()
    texts = df["text"].tolist()
    reps = {"embedding": embedder.embed(texts), "tfidf": tfidf_vectors(texts)}
    out: dict = {"n": len(df), "embedder": embedder.name, "representations": {}}
    for name, x in reps.items():
        sweep = sweep_k(x, K_RANGE, seed=seed)
        auto_k = choose_k(sweep)
        out["representations"][name] = {
            "at_k3": external_agreement(df["label"], fit_kmeans(x, 3, seed=seed).labels),
            "auto_k": auto_k,
            "at_auto_k": external_agreement(df["label"], fit_kmeans(x, auto_k, seed=seed).labels),
            "sweep": sweep.round(4).to_dict(orient="records"),
            "placebo": placebo_test(x, K_RANGE, n_null=n_null, seed=seed).to_dict(),
        }
    return out


def _representation_eval(x: np.ndarray, sentiment: pd.Series, n_null: int, seed: int) -> dict:
    placebo = placebo_test(x, K_RANGE, n_null=n_null, seed=seed)
    k = placebo.observed_k
    labels = fit_kmeans(x, k, seed=seed).labels
    null_x = gaussian_null(x, np.random.default_rng(seed + 7))
    return {
        "k": k,
        "placebo": placebo.to_dict(),
        "bootstrap_stability": bootstrap_stability(x, k, seed=seed),
        "split_half": split_half_replication(x, k, seed=seed),
        "split_half_placebo": split_half_replication(null_x, k, seed=seed),
        "sentiment_nmi": external_agreement(sentiment, labels)["nmi"],
        "cluster_sizes": np.bincount(labels).tolist(),
    }


def topic_eval(
    df: pd.DataFrame,
    embedder: Embedder,
    topics: dict[str, str] = TOPICS,
    n_null: int = 99,
    seed: int = 42,
) -> dict:
    alpha_each = ALPHA / len(topics)
    results = {"embedder": embedder.name, "alpha_per_test": alpha_each, "topics": {}}
    for topic, pattern in topics.items():
        t0 = time.time()
        subset = filter_by_regex(df, pattern)
        texts = subset["text"].astype(str).tolist()
        reps = {"embedding": embedder.embed(texts), "tfidf": tfidf_vectors(texts)}
        entry = {
            "pattern": pattern,
            "n": len(subset),
            "eval_set_hash": eval_set_hash(subset),
            "positive_share": float((subset["sentiment"] == "positive").mean()),
        }
        for name, x in reps.items():
            r = _representation_eval(x, subset["sentiment"], n_null, seed)
            r["placebo"]["passes"] = r["placebo"]["p_value"] <= alpha_each
            sh, shp = r["split_half"], r["split_half_placebo"]
            r["split_half_beats_placebo"] = sh["mean"] > shp["mean"] + 2 * shp["sd"]
            entry[name] = r
        entry["seconds"] = round(time.time() - t0, 1)
        results["topics"][topic] = entry
    return results


def faithfulness_eval(
    df: pd.DataFrame,
    embedder: Embedder,
    llm: ChatModel,
    topics: dict[str, str] = TOPICS,
    seed: int = 42,
) -> dict:
    """F1: summarise every cluster of every frozen topic (k by silhouette) and pool the
    summary -> centroid retrieval results across topics."""
    per_topic, margins, correct = {}, [], []
    for topic, pattern in topics.items():
        result = run(
            df, embedder=embedder, llm=llm, pattern=pattern, topic=topic, ks=K_RANGE, seed=seed
        )
        f = result.faithfulness
        per_topic[topic] = {
            "k": result.k,
            **f.to_dict(),
            "labels": [c.label for c in sorted(result.clusters, key=lambda c: c.cluster)],
        }
        margins += f.per_cluster_margin
        correct += f.per_cluster_correct
    chance = float(np.mean([1 / per_topic[t]["k"] for t in per_topic]))
    from scipy.stats import binomtest

    p = binomtest(int(sum(correct)), len(correct), chance, alternative="greater").pvalue
    return {
        "embedder": embedder.name,
        "llm": llm.name,
        "pooled": {
            "n_clusters": len(correct),
            "accuracy": float(np.mean(correct)),
            "chance": chance,
            "p_value": float(p),
            "mean_margin": float(np.mean(margins)),
            "passes": bool(np.mean(correct) >= 0.8 and p < 0.05),
        },
        "topics": per_topic,
    }


def save_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path
