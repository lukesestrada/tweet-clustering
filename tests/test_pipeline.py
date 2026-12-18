import pandas as pd
import pytest

from tests.conftest import KeywordEmbedder, ScriptedLLM
from tweet_clustering.embeddings import CachedEmbedder
from tweet_clustering.pipeline import run
from tweet_clustering.report import write_report

KEYWORDS = ["goal", "injury", "ticket"]


@pytest.fixture
def tweets():
    rows = []
    for i in range(20):
        rows += [
            (f"what a goal by number {i} at soccer", "positive"),
            (f"soccer injury news {i}, out for weeks", "negative"),
            (f"soccer ticket prices are a joke {i}", "negative"),
            (f"nothing to do with the topic {i}", "positive"),
        ]
    return pd.DataFrame(rows, columns=["text", "sentiment"])


def summary_for(prompt: str) -> str:
    for kw in KEYWORDS:
        if prompt.count(kw) >= 10:
            return f"Users in this group talk about {kw}.\nLabel: {kw}"
    return "Unclear.\nLabel: unclear"


def test_run_end_to_end(tweets, tmp_path):
    llm = ScriptedLLM(summary_for)
    embedder = KeywordEmbedder(KEYWORDS)
    result = run(tweets, embedder=embedder, llm=llm, pattern=r"\bsoccer\b", ks=range(2, 6))

    assert result.n_tweets == 60
    assert result.k == 3 and result.k_chosen_automatically
    assert sorted(c.label for c in result.clusters) == sorted(KEYWORDS)
    assert result.faithfulness.accuracy == 1.0
    goal = next(c for c in result.clusters if c.label == "goal")
    assert goal.positive_share == 1.0

    out = write_report(result, tmp_path / "report")
    assert (out / "report.md").read_text().count("## ") == 3
    assert (out / "k_sweep.png").exists() and (out / "assignments.csv").exists()


def test_run_without_llm_skips_summaries(tweets):
    result = run(tweets, embedder=KeywordEmbedder(KEYWORDS), pattern=r"soccer", k=3)
    assert not result.k_chosen_automatically
    assert result.faithfulness is None and all(c.summary == "" for c in result.clusters)
    assert result.notes


def test_topic_without_llm_or_pattern_fails(tweets):
    with pytest.raises(ValueError):
        run(tweets, embedder=KeywordEmbedder(KEYWORDS), topic="soccer")


def test_cached_embedder_reuses_vectors(tmp_path):
    inner = KeywordEmbedder(KEYWORDS)
    cached = CachedEmbedder(inner, cache_dir=tmp_path)
    first = cached.embed(["a goal", "an injury", "a goal"])
    again = CachedEmbedder(inner, cache_dir=tmp_path).embed(["an injury", "a goal"])
    assert inner.calls == 1
    assert (again[1] == first[0]).all()
