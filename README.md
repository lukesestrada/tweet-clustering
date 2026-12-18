# tweet-clustering

Clustering tweets by topic.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
cp .env.example .env   # add API keys if needed
```

## Usage

```sh
uv run pytest          # run tests
uv run ruff check .    # lint
uv run ruff format .   # format
```

## Layout

```
src/tweet_clustering/   package code
tests/                  tests
data/raw/               input data (git-ignored)
data/processed/         intermediate outputs (git-ignored)
notebooks/              exploration
```
