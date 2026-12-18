# Evaluation plan

Written before any of these tests were run on the rewrite. Thresholds, test families and kill
criteria are fixed here. Results go in [results.md](results.md), including the ones that fail.

## Question

Do sentence embeddings + k-means find real, replicable sub-conversations within a topic's tweets,
and do LLM summaries describe the clusters they were written for?

"Real" means more cluster structure than a no-cluster placebo with the same mean and covariance
would produce, and the same partition from independent halves of the data.

## Data

* **Synthetic set**: 60 tweets, 3 labelled groups of 20 (from the original project). Best case
  only: the tweets were LLM-written and the groups were made to be separable.
* **Frozen topic sets**: Sentiment140 (1.6M tweets, Apr–Jun 2009), deduplicated, filtered by
  the four regexes the original project's GPT produced (`frozen_topics.py`): *iran election,
  financial crisis, obama, soccer*. The patterns are fixed and each matched set is fingerprinted
  (sha256 of sorted tweet ids), so it can't change between runs without that showing.
* No tuning against these sets: the k range (2–10), seeds, null size and thresholds are set
  in this document, not chosen after seeing results.

## Settings

* Embeddings: local `all-MiniLM-L6-v2` (384-d), runnable without an API key. The OpenAI
  `text-embedding-3-large` run is a separate, labelled replication when a key is available.
* Baseline: TF-IDF → 100-component LSA, same clustering and tests.
* k range 2–10; k chosen by maximum cosine silhouette.
* Seed 42 throughout.

## Hypotheses and pass/fail criteria

| ID | Hypothesis | Test | Pass | Kill |
|----|------------|------|------|------|
| S1 | Embeddings recover the 3 synthetic groups at k=3 | ARI vs labels | ARI ≥ 0.80 | ARI < 0.50 |
| S2 | Silhouette picks the right k on synthetic data | argmax silhouette over k=2–10 | k = 3 | k ≠ 3 |
| S3 | Embeddings beat TF-IDF on synthetic data | ARI at k=3, both | embedding ARI > TF-IDF ARI | (descriptive) |
| **P1** | **Each real topic has cluster structure beyond a no-cluster placebo** | best silhouette vs 99 matched-Gaussian placebos; each placebo also takes its best k over 2–10 | p ≤ 0.0125 per topic | p > 0.0125 → no evidence of clusters for that topic |
| P2 | Real-topic clusters replicate out of sample | split-half replication ARI on 20% held-out tweets (20 repeats), compared with the same on one placebo draw | real mean ARI > placebo mean + 2 sd | real ≤ placebo |
| P3 | Embeddings give more replicable clusters than TF-IDF | P2 statistic, both representations | (descriptive) | — |
| F1 | LLM summaries are faithful to their clusters | summary → centroid retrieval accuracy, pooled over all clusters in all four topics | accuracy ≥ 0.80 and binomial p < 0.05 vs chance | accuracy ≤ chance |

**Error budget.** P1 is the primary family: 4 tests (one per topic) sharing α = 0.05 with
Bonferroni, so each is tested at 0.0125. With 99 placebos the smallest possible p is 0.01, so
each test can pass. P2, P3 and S3 are descriptive and get no significance claims. F1 is one
pooled test.

**Secondary, descriptive only.** NMI between clusters and Sentiment140's sentiment labels.
Those labels come from emoticons (distant supervision), so they're noisy, and this only asks
whether the clusters track sentiment at all.

## Known weaknesses of these tests

* Split-half stability isn't proof of clusters: k-means on a single anisotropic Gaussian can
  also split stably along its main axes. That's why P2 compares against a placebo, not an
  absolute threshold.
* The matched-Gaussian null keeps second-moment structure only. Heavy tails or near-duplicate
  tweets (retweets, templates) can lift silhouette without a meaningful sub-conversation.
  Central tweets are inspected by hand for this.
* F1 checks that a summary points at the right cluster, not that every sentence in it is
  true. An LLM judge calibrated against human labels is the next step (not done here).
