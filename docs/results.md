# Results

The tests in [eval_plan.md](eval_plan.md), run on 2026-12-18 with the local
`all-MiniLM-L6-v2` embeddings (seed 42, 99 placebos per test). Raw output:
[`reports/evals/synthetic_local.json`](../reports/evals/synthetic_local.json),
[`reports/evals/topics_local.json`](../reports/evals/topics_local.json).

**Not run yet:** the OpenAI-embedding replication and the summary faithfulness test (F1), which
both need an `OPENAI_API_KEY`. F1 is still untested; nothing here supports a claim about
summary quality.

## Scorecard

| ID | Hypothesis | Result | Verdict |
|----|------------|--------|---------|
| S1 | Embeddings recover the 3 synthetic groups at k=3 (pass ≥ 0.80, kill < 0.50) | ARI 0.52 | **Inconclusive**: above the kill line, below the bar |
| S2 | Silhouette picks k = 3 on synthetic data | picks k = 2 | **Fail** |
| S3 | Embeddings beat TF-IDF on synthetic data | ARI 0.52 vs 0.10 | **Pass** |
| P1 | Cluster structure beyond a no-cluster placebo (α = 0.0125 each) | 3 of 4 topics pass; *obama* fails (p = 0.89) | **Pass for 3 topics, fail for obama** |
| P2 | Held-out replication beats placebo | 3 of 4; *financial crisis* fails | **Pass for 3 topics, fail for financial crisis** |
| P3 | Embeddings replicate better than TF-IDF | not comparable as run (different k) | **No conclusion** (see below) |
| F1 | Summaries point to their own cluster | not run | **Untested** |

## Synthetic set (best case, 60 tweets, 3 groups)

| Representation | ARI at k=3 | NMI at k=3 | k chosen by silhouette | placebo p |
|---|---|---|---|---|
| MiniLM embeddings | 0.52 | 0.56 | 2 | 0.14 |
| TF-IDF + LSA | 0.10 | 0.16 | 10 | 1.00 |
| *mpnet embeddings (exploratory, not planned)* | *0.85* | *0.82* | *2* | — |

MiniLM separates the two party-criticism groups well (19/20 and 18/20) but splits the Ukraine
group: 8 of its 20 tweets land elsewhere. None of those 8 name Ukraine. Some are generic
complaints about politics that the text alone can't place; others mention war, bombs or
missiles and should have been caught. The larger mpnet model, tried afterwards and labelled
exploratory, gets the groups almost right, so the embedding model is a large lever. Neither
model's silhouette picks k = 3: in the best case the criterion still prefers merging groups.

## Frozen real topics

Each matched set is fingerprinted (sha256 of sorted ids, first 16 hex characters).

| Topic | n | Rep. | k | Silhouette (placebo mean / 95th pct) | p | Bootstrap ARI | Held-out ARI (placebo) |
|---|---|---|---|---|---|---|---|
| iran election `79f21354` | 510 | emb | 8 | 0.078 (0.066 / 0.072) | **0.01** | 0.43 | 0.26 (0.11) |
| | | tfidf | 10 | 0.096 (0.047 / 0.052) | **0.01** | 0.35 | 0.28 (0.06) |
| financial crisis `1f7aba07` | 266 | emb | 2 | 0.112 (0.081 / 0.097) | **0.01** | 0.67 | 0.39 (0.29) ✗ |
| | | tfidf | 9 | 0.076 (0.048 / 0.055) | **0.01** | 0.39 | 0.27 (0.04) |
| obama `e62b6ddd` | 473 | emb | 3 | 0.051 (0.055 / 0.060) | 0.89 ✗ | 0.81 | 0.50 (0.24) |
| | | tfidf | 10 | 0.088 (0.041 / 0.045) | **0.01** | 0.36 | 0.21 (0.04) |
| soccer `f7e7b78b` | 2,173 | emb | 2 | 0.061 (0.055 / 0.058) | **0.01** | 0.96 | 0.85 (0.19) |
| | | tfidf | 10 | 0.107 (0.058 / 0.061) | **0.01** | 0.49 | 0.48 (0.14) |

p = 0.01 is the smallest value 99 placebos can give: the real data beat every placebo draw.

Clusters vs Sentiment140's sentiment labels: NMI ≤ 0.09 everywhere (≈ 0 for soccer and
financial crisis). The clusters don't line up with positive/negative sentiment.

## What the numbers mean, and what failed

**1. The structure is real but weak.** Where embeddings pass the placebo test, they pass by a
small margin: silhouettes of 0.06–0.11 against placebo means of 0.05–0.08. That's
statistically clear and practically thin. The clusters are regions of a continuous cloud, not
separate islands, which matches the shapeless elbow plots in the original project.

**2. Passing every test isn't the same as finding a sub-conversation.** Soccer is the strongest
result in the table: held-out ARI 0.85 against 0.19 for the placebo, bootstrap ARI 0.96. Reading
the clusters shows what they are: tweets that say *"soccer"* vs tweets that say *"football"*.
Financial crisis (k = 2) splits mostly by form: longer @-replies about not being able to afford
things vs short "this recession sucks" tweets. Both are repeatable structure, and neither is
what an analyst wants. The statistical tests can't tell these apart from meaningful clusters;
only reading them can. A useful next test would be a lexical placebo: is the partition
predictable from which regex term matched, or from tweet length? If so, it's surface form.

**3. Choosing k by silhouette fails.** It picked k = 2 on the synthetic set (truth: 3) and k = 2
for soccer and financial crisis, where the split is the surface one above. TF-IDF goes to the
top of the range (k = 9–10) on almost every topic, meaning it has no interior optimum. The
original project couldn't choose k from the elbow plot. A computable criterion makes the choice
reproducible, but not right.

**4. The obama topic shows no cluster structure** in the embeddings (silhouette below the
placebo mean). The original report's "Obama swats a fly" cluster isn't separated at k = 3. It
may exist at a larger k, but a small cluster found by reading output after choosing k isn't
evidence.

**5. TF-IDF passes the placebo test more easily than embeddings, which says more about the
test than about TF-IDF.** TF-IDF vectors are sparse and far from Gaussian, and near-duplicate
tweets ("Playing soccer", "playing soccer with …") form tight groups. A matched-Gaussian null
doesn't model either, so TF-IDF beats it easily. This was listed as a known weakness in the plan.

**6. P3 can't be read as designed.** ARI depends on k, and the two representations chose very
different k (2–3 vs 9–10), so their replication scores aren't comparable. The comparison has to
be redone at a fixed, shared k. Logged as a design error in the plan, not quietly fixed.

## What would change the conclusions

* OpenAI `text-embedding-3-large` instead of MiniLM (the exploratory mpnet result suggests a
  stronger model helps a lot on the synthetic set).
* A dataset with dense, time-local conversation (one hashtag, one day). The original report
  blamed the corpus's gaps and spread, and that critique still stands.
* Running F1, then an LLM judge calibrated against hand labels for summary accuracy.
