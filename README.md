# tweet-clustering

Finding and summarising the sub-conversations inside a topic on Twitter: filter tweets to a
topic, embed them, cluster with k-means, and have an LLM summarise each cluster. Evaluations
then check whether the clusters are real structure and whether the summaries describe the
clusters they were written for.

This is a rewrite of my Applied Machine Learning final project
([original repo](https://github.com/lukesestrada/AML-Final-Project), Colab notebooks plus a
written report). The rewrite turns the notebooks into a tested package with a CLI and replaces
"looks reasonable" with placebo-controlled, out-of-sample tests written down before they were
run.

## The question

Given a large pile of short posts about a topic, can sentence embeddings + clustering pull out
the distinct things people are saying about it, quickly enough to be useful (for example to a
campaign team that wants to know how a speech landed)?

Made testable:

1. Do the clusters show more structure than data with the same mean and covariance but no
   clusters would?
2. Do they replicate: does a model fit on one half of the tweets partition *held-out* tweets
   the same way as a model fit on the other half?
3. Are the LLM summaries faithful: does each summary point back to its own cluster?

## Data

[Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140): 1.6M English tweets,
6 Apr – 25 Jun 2009, with emoticon-derived positive/negative labels. After unescaping HTML and
dropping exact duplicates, 1,581,466 tweets remain. Collection is very uneven: 33 of the 81
days in the range have no tweets. So only topics discussed over several weeks are visible.
Exploration is in [`notebooks/01_early_exploration.ipynb`](notebooks/01_early_exploration.ipynb).

Four topics are evaluated, each filtered by a **frozen** regex (the exact patterns GPT
generated in the original project, so the eval sets can't drift): *iran election* (510
tweets), *financial crisis* (266), *obama* (473), *soccer* (2,173). A 60-tweet synthetic set
with 3 known groups is the best-case sanity check.

## How it works

```
topic ──LLM──▶ regex ──▶ matching tweets ──▶ embeddings ──▶ k-means (k by silhouette)
                                                                 │
                     per cluster: central tweets + LLM summary ◀─┘
                     faithfulness check: summary embedding → nearest centroid
```

| Module | Does |
|---|---|
| [`data.py`](src/tweet_clustering/data.py) | load raw CSV, unescape HTML, dedupe, parse dates, decode labels |
| [`topic_filter.py`](src/tweet_clustering/topic_filter.py) | LLM-written topic regex (validated, retried if it doesn't compile) and filtering |
| [`embeddings.py`](src/tweet_clustering/embeddings.py) | OpenAI or local sentence-transformers embeddings, cached on disk |
| [`clustering.py`](src/tweet_clustering/clustering.py) | k-means, k sweep (inertia + silhouette), central tweets |
| [`summarize.py`](src/tweet_clustering/summarize.py) | plain-prose cluster summaries + labels |
| [`evaluation.py`](src/tweet_clustering/evaluation.py) | placebo test, bootstrap and split-half stability, TF-IDF baseline, summary faithfulness |
| [`pipeline.py`](src/tweet_clustering/pipeline.py), [`report.py`](src/tweet_clustering/report.py), [`cli.py`](src/tweet_clustering/cli.py) | end-to-end run, Markdown/JSON/plots, command line |
| [`experiments.py`](src/tweet_clustering/experiments.py) | the evaluations in [`docs/eval_plan.md`](docs/eval_plan.md) |

## How it was tested

The plan, with every threshold and kill criterion, is in
[`docs/eval_plan.md`](docs/eval_plan.md) and was written before the tests ran. In short:

* **Placebo (primary test).** For each topic, compare the best cosine silhouette over k = 2–10
  with the same statistic on 99 placebo datasets: Gaussian, same mean and covariance as the real
  embeddings, no clusters. Each placebo also takes its own best k, so picking k by silhouette
  isn't an unfair advantage. Four topics form one family at α = 0.05, Bonferroni-corrected to
  0.0125 each.
* **Out-of-sample replication.** Hold out 20% of a topic's tweets, fit k-means separately on the
  two halves of the rest, label the held-out tweets with both models and measure agreement
  (ARI). Repeated 20 times, and compared with the same procedure on placebo data, because
  k-means splits even structureless anisotropic data in a repeatable way.
* **Baseline.** Every test is repeated on TF-IDF + LSA vectors.
* **Summary faithfulness.** Each summary is embedded and should be nearest to its own
  cluster's centroid (chance = 1/k). This would have flagged the original's Obama cluster, where
  a negative cluster got an upbeat summary.

## Results and what failed

Full numbers: [`docs/results.md`](docs/results.md). Raw outputs: [`reports/evals/`](reports/evals/).

Local `all-MiniLM-L6-v2` embeddings; OpenAI replication and the summary test still to run.

| Test | Result |
|---|---|
| Synthetic, 3 groups at k = 3 | ARI 0.52 (TF-IDF: 0.10). Inconclusive against the 0.80 bar |
| Silhouette picks the true k (synthetic) | **Fails**: picks 2 instead of 3 |
| Beats no-cluster placebo (4 topics, Bonferroni) | 3 of 4 pass; **obama fails** (p = 0.89) |
| Held-out replication beats placebo | 3 of 4; **financial crisis fails** |
| Summary faithfulness | **Not run yet** (needs an API key) |

What I take from it:

* **The clusters are real but weak**: silhouettes of 0.06–0.11 against placebo means of
  0.05–0.08. They're regions of one continuous cloud, not separate groups.
* **The strongest result is a false positive in practice.** Soccer splits into two clusters
  that replicate almost perfectly on held-out tweets (ARI 0.85 vs 0.19 for placebo), and the
  split is just tweets saying *"soccer"* vs tweets saying *"football"*. Statistical tests confirm
  the structure exists; only reading the clusters shows it's vocabulary, not a
  sub-conversation. The next test I'd add is a lexical placebo (can the partition be predicted
  from which keyword matched?).
* **Picking k by silhouette doesn't work** here: it picks 2 on the synthetic set and the
  surface-level 2-way splits on real topics.
* **The embedding model matters a lot.** A larger local model (exploratory) lifts synthetic ARI
  from 0.52 to 0.85.
* One planned comparison (embeddings vs TF-IDF replication) turned out to be invalid as
  designed: ARI depends on k and the two chose different k. Recorded as a design error.

## Changes from the original

* **Removed:** asking GPT to "guess the tweet" from a printed centroid vector. It never worked:
  a language model can't invert a 3,072-number embedding it has never seen.
* **Summaries are prose, not tweets.** The old prompt asked for "a single short tweet capturing
  the average sentiment"; the outputs were hashtag-and-emoji tweets, and in one case (Obama, cluster 2) a
  negative cluster got an upbeat summary. The new prompt asks for 2–3 neutral sentences plus a label, and draws on central
  *and* random members of the cluster.
* **k is chosen automatically** (max silhouette, overridable with `--k`) and the run no longer
  stops for input. The elbow plot is still saved.
* **Bugs fixed:** the raw CSV has no header, so reading it with pandas' default header dropped
  the first tweet; a plotting call overwrote the sentiment labels with timestamps before the
  processed file was saved; text was never HTML-unescaped (that's why some tweets appeared
  longer than 140 characters, not "exactly 140" as the original report said).
* **Dropped metrics:** Euclidean distance to centroid (uninterpretable, as the report noted).
* **Reproducibility:** frozen topic patterns with eval-set hashes, seeds throughout, cached
  embeddings, a local model so everything except summaries runs without an API key, tests and CI.

## Running it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). The data is not in the repo:
download `training.1600000.processed.noemoticon.csv` from Kaggle and save it as
`data/raw/sentiment140.csv`.

```sh
uv sync --extra local                 # --extra local adds the free sentence-transformers model
cp .env.example .env                  # optional: add OPENAI_API_KEY

uv run tweet-clustering prepare       # raw CSV -> data/processed/tweets.parquet

# One topic, end to end (needs OPENAI_API_KEY for the regex and the summaries):
uv run tweet-clustering run --topic "iran election"
# Without a key: give the regex yourself; clusters and central tweets, no summaries:
uv run tweet-clustering run --regex '#?iran\s*election' --backend local

# Evaluations (written to reports/evals/):
uv run tweet-clustering eval synthetic --backend local
uv run tweet-clustering eval topics --backend local      # ~minutes; 99 placebos per test
uv run tweet-clustering eval faithfulness                # needs OPENAI_API_KEY

uv run pytest                                            # tests use fakes; no network
```

Without a key everything defaults to the local `all-MiniLM-L6-v2` model; with
`OPENAI_API_KEY` set it uses `text-embedding-3-large` and `gpt-5.4-mini` (override with
`TC_EMBEDDING_BACKEND`, `TC_CHAT_MODEL`, see `.env.example`).
