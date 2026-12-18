"""Write a run's results to disk: Markdown report, JSON, cluster assignments and plots."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .pipeline import RunResult  # noqa: E402


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


def plot_k_sweep(result: RunResult, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(result.sweep["k"], result.sweep["inertia"], marker="o")
    ax1.set(title="Elbow (inertia)", xlabel="k", ylabel="within-cluster SSE")
    ax2.plot(result.sweep["k"], result.sweep["silhouette"], marker="o")
    ax2.axvline(result.k, color="grey", linestyle="--", linewidth=1)
    ax2.set(title=f"Cosine silhouette (k = {result.k} used)", xlabel="k", ylabel="silhouette")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def to_markdown(result: RunResult) -> str:
    how = "chosen by max silhouette" if result.k_chosen_automatically else "set by user"
    lines = [
        f"# Clusters: {result.topic or 'custom pattern'}",
        "",
        f"- Pattern: `{result.pattern}`",
        f"- Tweets matched: {result.n_tweets:,}",
        f"- Embeddings: `{result.embedder}`",
        f"- k = {result.k} ({how}); cosine silhouette = {result.silhouette:.3f}",
    ]
    if result.faithfulness:
        f = result.faithfulness
        lines.append(
            f"- Summary faithfulness: {f.accuracy:.0%} of summaries closest to their own cluster "
            f"(chance {f.chance:.0%}, p = {f.p_value:.3g}), mean margin {f.mean_margin:+.3f}"
        )
    lines += [f"- Note: {n}" for n in result.notes]
    lines += ["", "![k sweep](k_sweep.png)", ""]
    for r in result.clusters:
        title = r.label or f"Cluster {r.cluster}"
        lines += [f"## {title} ({r.size:,} tweets, {r.share:.0%})", ""]
        if r.summary:
            lines += [r.summary, ""]
        meta = []
        if r.positive_share is not None:
            meta.append(f"positive-label share {r.positive_share:.0%}")
        if r.faithful is not None:
            mark = "pass" if r.faithful else "FAIL"
            meta.append(f"faithfulness {mark} (margin {r.faithfulness_margin:+.3f})")
        if meta:
            lines += ["_" + "; ".join(meta) + "_", ""]
        lines += ["Most central tweets:", ""]
        lines += [f"> {' '.join(t.split())}" + "\n" for t in r.central_tweets]
    return "\n".join(lines)


def write_report(result: RunResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_k_sweep(result, out / "k_sweep.png")
    (out / "report.md").write_text(to_markdown(result), encoding="utf-8")
    payload = {
        "topic": result.topic,
        "pattern": result.pattern,
        "n_tweets": result.n_tweets,
        "embedder": result.embedder,
        "k": result.k,
        "k_chosen_automatically": result.k_chosen_automatically,
        "silhouette": result.silhouette,
        "sweep": result.sweep.to_dict(orient="records"),
        "clusters": [asdict(c) for c in result.clusters],
        "faithfulness": result.faithfulness.to_dict() if result.faithfulness else None,
        "notes": result.notes,
    }
    (out / "result.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    cols = [
        c for c in ["id", "created_at", "sentiment", "text", "cluster"] if c in result.assignments
    ]
    result.assignments[cols].to_csv(out / "assignments.csv", index=False)
    return out
