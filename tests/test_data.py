import pandas as pd

from tweet_clustering.data import clean, load_raw, parse_dates

RAW = (
    '"0","1","Mon Apr 06 22:19:45 PDT 2009","NO_QUERY","a","first tweet"\n'
    '"4","2","Mon Apr 06 22:19:49 PDT 2009","NO_QUERY","b","second tweet"\n'
    '"4","3","Tue Apr 07 01:00:00 PDT 2009","NO_QUERY","c","second tweet"\n'
    '"0","4","Tue Apr 07 01:00:01 PDT 2009","NO_QUERY","d","rock &amp; roll"\n'
)


def test_clean_unescapes_html(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(RAW, encoding="latin-1")
    df, _ = clean(load_raw(path))
    assert df["text"].iloc[-1] == "rock & roll"


def test_load_raw_keeps_first_row(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(RAW, encoding="latin-1")
    df = load_raw(path)
    assert len(df) == 4
    assert df.loc[0, "text"] == "first tweet"
    assert list(df.columns) == ["target", "id", "date", "flag", "user", "text"]


def test_parse_dates_converts_pdt_to_utc():
    ts = parse_dates(pd.Series(["Mon Apr 06 22:19:45 PDT 2009"]))
    assert str(ts.iloc[0]) == "2009-04-07 05:19:45+00:00"


def test_clean_dedupes_and_keeps_sentiment(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(RAW, encoding="latin-1")
    raw = load_raw(path)
    df, report = clean(raw)
    assert report.duplicate_text == 1 and report.rows_out == 3
    assert df["sentiment"].tolist() == ["negative", "positive", "negative"]
    assert raw["target"].tolist() == [0, 4, 4, 0]  # input untouched
