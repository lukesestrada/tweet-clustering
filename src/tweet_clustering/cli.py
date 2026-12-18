"""Command line: ``tweet-clustering prepare | run | eval``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import config


def _cmd_prepare(args: argparse.Namespace) -> None:
    from .data import prepare

    print(prepare(args.raw, args.out))
    print(f"wrote {args.out}")


def _make_llm():
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from .llm import OpenAIChat

    return OpenAIChat()


def _cmd_run(args: argparse.Namespace) -> None:
    from .data import load_processed
    from .embeddings import make_embedder
    from .pipeline import run
    from .report import slugify, write_report

    if not args.topic and not args.regex:
        sys.exit("Give --topic (regex written by the LLM) or --regex.")
    llm = _make_llm()
    if args.topic and not args.regex and llm is None:
        sys.exit("--topic needs OPENAI_API_KEY to write the regex; pass --regex instead.")

    df = load_processed(args.data)
    result = run(
        df,
        embedder=make_embedder(args.backend),
        llm=llm,
        topic=args.topic,
        pattern=args.regex,
        k=args.k,
        summarize=not args.no_summaries,
    )
    out = write_report(result, Path(args.out) / slugify(args.topic or args.regex))
    print(f"{result.n_tweets:,} tweets, k={result.k}, silhouette={result.silhouette:.3f}")
    for note in result.notes:
        print("note:", note)
    print(f"report: {out / 'report.md'}")


def _cmd_eval(args: argparse.Namespace) -> None:
    from .data import load_processed
    from .embeddings import make_embedder
    from .experiments import faithfulness_eval, save_json, synthetic_eval, topic_eval

    embedder = make_embedder(args.backend)
    tag = args.backend or config.default_backend()
    out = Path(args.out)
    if args.which in ("synthetic", "all"):
        path = save_json(
            synthetic_eval(embedder, n_null=args.n_null), out / f"synthetic_{tag}.json"
        )
        print("wrote", path)
    if args.which in ("topics", "all"):
        df = load_processed(args.data)
        path = save_json(topic_eval(df, embedder, n_null=args.n_null), out / f"topics_{tag}.json")
        print("wrote", path)
    if args.which in ("faithfulness", "all"):
        llm = _make_llm()
        if llm is None:
            print("skipping faithfulness eval: needs OPENAI_API_KEY")
        else:
            df = load_processed(args.data)
            path = save_json(faithfulness_eval(df, embedder, llm), out / f"faithfulness_{tag}.json")
            print("wrote", path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tweet-clustering", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="clean the raw Sentiment140 CSV into parquet")
    p.add_argument("--raw", default=config.RAW_CSV)
    p.add_argument("--out", default=config.PROCESSED_PARQUET)
    p.set_defaults(func=_cmd_prepare)

    r = sub.add_parser("run", help="cluster and summarise the tweets about one topic")
    r.add_argument("--topic", help="topic in plain words; an LLM writes the regex")
    r.add_argument("--regex", help="use this regex instead of generating one")
    r.add_argument("--k", type=int, help="number of clusters (default: best silhouette)")
    r.add_argument("--backend", choices=["openai", "local"], help="embedding backend")
    r.add_argument("--no-summaries", action="store_true")
    r.add_argument("--data", default=config.PROCESSED_PARQUET)
    r.add_argument("--out", default=config.REPORTS_DIR / "runs")
    r.set_defaults(func=_cmd_run)

    e = sub.add_parser("eval", help="run the evaluations in docs/eval_plan.md")
    e.add_argument("which", choices=["synthetic", "topics", "faithfulness", "all"])
    e.add_argument("--backend", choices=["openai", "local"])
    e.add_argument("--n-null", type=int, default=99)
    e.add_argument("--data", default=config.PROCESSED_PARQUET)
    e.add_argument("--out", default=config.REPORTS_DIR / "evals")
    e.set_defaults(func=_cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
