"""End-to-end run: topic -> regex filter -> embed -> cluster -> summarise -> check summaries."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .clustering import central_indices, choose_k, default_k_range, fit_kmeans, silhouette, sweep_k
from .embeddings import Embedder
from .evaluation import FaithfulnessResult, summary_faithfulness
from .llm import ChatModel
from .summarize import sample_for_summary, summarize_cluster
from .topic_filter import filter_by_regex, generate_topic_regex


@dataclass
class ClusterReport:
    cluster: int
    size: int
    share: float
    central_tweets: list[str]
    label: str = ""
    summary: str = ""
    positive_share: float | None = None
    faithful: bool | None = None
    faithfulness_margin: float | None = None


@dataclass
class RunResult:
    topic: str | None
    pattern: str | None
    n_tweets: int
    embedder: str
    k: int
    k_chosen_automatically: bool
    silhouette: float
    sweep: pd.DataFrame
    clusters: list[ClusterReport]
    assignments: pd.DataFrame
    faithfulness: FaithfulnessResult | None = None
    notes: list[str] = field(default_factory=list)


def run(
    df: pd.DataFrame,
    *,
    embedder: Embedder,
    llm: ChatModel | None = None,
    topic: str | None = None,
    pattern: str | None = None,
    k: int | None = None,
    ks: range | list[int] | None = None,
    summarize: bool = True,
    n_central: int = 10,
    n_random: int = 10,
    n_display: int = 5,
    seed: int = 42,
) -> RunResult:
    notes: list[str] = []

    if pattern is None and topic is not None:
        if llm is None:
            raise ValueError("Generating a regex from a topic needs an LLM; pass pattern= instead.")
        pattern = generate_topic_regex(topic, llm)
    subset = filter_by_regex(df, pattern) if pattern else df.reset_index(drop=True)
    if len(subset) < 3:
        raise ValueError(f"Only {len(subset)} tweets matched {pattern!r}; nothing to cluster.")

    texts = subset["text"].astype(str).tolist()
    x = embedder.embed(texts)

    ks = ks if ks is not None else default_k_range(len(subset))
    sweep = sweep_k(x, ks, seed=seed)
    auto = k is None
    k = choose_k(sweep) if auto else k
    fit = fit_kmeans(x, k, seed=seed)

    summaries_on = summarize and llm is not None
    if summarize and llm is None:
        notes.append("Summaries skipped: no LLM configured (set OPENAI_API_KEY).")

    clusters: list[ClusterReport] = []
    for c in range(k):
        ranked = central_indices(x, fit.labels, fit.centroids[c], c)
        report = ClusterReport(
            cluster=c,
            size=len(ranked),
            share=len(ranked) / len(subset),
            central_tweets=[texts[i] for i in ranked[:n_display]],
        )
        if "sentiment" in subset.columns:
            report.positive_share = float((subset["sentiment"].iloc[ranked] == "positive").mean())
        if summaries_on:
            sample = sample_for_summary(ranked, n_central, n_random, seed=seed + c)
            s = summarize_cluster([texts[i] for i in sample], llm)
            report.label, report.summary = s.label, s.summary
        clusters.append(report)

    faithfulness = None
    if summaries_on:
        summary_vecs = embedder.embed([f"{r.label}. {r.summary}" for r in clusters])
        faithfulness = summary_faithfulness(summary_vecs, fit.centroids)
        for r, ok, margin in zip(
            clusters,
            faithfulness.per_cluster_correct,
            faithfulness.per_cluster_margin,
            strict=True,
        ):
            r.faithful, r.faithfulness_margin = ok, margin

    assignments = subset.assign(cluster=fit.labels)
    return RunResult(
        topic=topic,
        pattern=pattern,
        n_tweets=len(subset),
        embedder=embedder.name,
        k=k,
        k_chosen_automatically=auto,
        silhouette=silhouette(x, fit.labels, seed),
        sweep=sweep,
        clusters=sorted(clusters, key=lambda r: -r.size),
        assignments=assignments,
        faithfulness=faithfulness,
        notes=notes,
    )


def embeddings_for(result: RunResult, embedder: Embedder) -> np.ndarray:
    """Re-fetch the (cached) vectors behind a result, e.g. for extra analysis in a notebook."""
    return embedder.embed(result.assignments["text"].astype(str).tolist())
