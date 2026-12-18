"""Loading and cleaning the Sentiment140 corpus.

Source: https://www.kaggle.com/datasets/kazanova/sentiment140 (originally
http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip). The CSV has no header row.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ["target", "id", "date", "flag", "user", "text"]
SENTIMENT = {0: "negative", 2: "neutral", 4: "positive"}
_DATE_FORMAT = "%a %b %d %H:%M:%S %Y"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV. ``header=None`` matters: the file has no header row, and reading it
    with the default header silently turns the first tweet into column names."""
    return pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        encoding="latin-1",
        dtype={"target": "int8", "id": "int64", "flag": "string", "user": "string"},
    )


def parse_dates(dates: pd.Series) -> pd.Series:
    """Parse strings like ``Mon Apr 06 22:19:49 PDT 2009`` into tz-aware UTC timestamps.

    pandas can't parse the ``PDT`` abbreviation, so it is stripped and the times are localised
    to America/Los_Angeles (every row in the corpus is PDT)."""
    without_tz = dates.str.replace(r" P[DS]T ", " ", regex=True)
    naive = pd.to_datetime(without_tz, format=_DATE_FORMAT)
    return naive.dt.tz_localize("America/Los_Angeles").dt.tz_convert("UTC")


@dataclass(frozen=True)
class CleaningReport:
    rows_in: int
    null_text: int
    duplicate_text: int
    rows_out: int

    def __str__(self) -> str:
        return (
            f"{self.rows_in:,} rows in -> dropped {self.null_text:,} null and "
            f"{self.duplicate_text:,} duplicate texts -> {self.rows_out:,} rows out"
        )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Unescape HTML entities, drop null and exact-duplicate texts, parse dates, and decode the
    sentiment label.

    The raw text is HTML-escaped (``&quot;``, ``&amp;``, ...): about 94k tweets contain
    entities, and they account for nearly all tweets that appear longer than 140 characters.
    Left in, they become tokens like "quot" for TF-IDF and noise for embeddings.

    Returns a new frame; the input is not modified."""
    rows_in = len(df)
    out = df.dropna(subset=["text"])
    null_text = rows_in - len(out)
    out = out.assign(text=out["text"].map(html.unescape))
    before_dedup = len(out)
    out = out.drop_duplicates(subset="text", keep="first")
    duplicate_text = before_dedup - len(out)

    out = out.assign(
        created_at=parse_dates(out["date"]),
        sentiment=out["target"].map(SENTIMENT).astype("string"),
        text=out["text"].astype("string"),
    ).drop(columns=["date", "flag"])
    out = out.reset_index(drop=True)
    return out, CleaningReport(rows_in, null_text, duplicate_text, len(out))


def prepare(raw_path: str | Path, out_path: str | Path) -> CleaningReport:
    """Raw CSV -> cleaned parquet."""
    df, report = clean(load_raw(raw_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return report


def load_processed(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
