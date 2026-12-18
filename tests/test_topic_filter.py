import pandas as pd
import pytest

from tests.conftest import ScriptedLLM
from tweet_clustering.topic_filter import (
    RegexGenerationError,
    clean_regex,
    filter_by_regex,
    generate_topic_regex,
)


@pytest.mark.parametrize(
    "raw",
    [
        r"\b(soccer|football)\b",
        "```regex\n\\b(soccer|football)\\b\n```",
        r"Regex: \b(soccer|football)\b",
        r"`\b(soccer|football)\b`",
    ],
)
def test_clean_regex_strips_wrapping(raw):
    assert clean_regex(raw) == r"\b(soccer|football)\b"


def test_clean_regex_rejects_invalid():
    with pytest.raises(RegexGenerationError):
        clean_regex(r"\b(unclosed")


def test_generate_retries_after_invalid_pattern():
    answers = iter([r"(bad", r"\bsoccer\b"])
    llm = ScriptedLLM(lambda _: next(answers))
    assert generate_topic_regex("soccer", llm) == r"\bsoccer\b"
    assert "was invalid" in llm.prompts[1]


def test_filter_by_regex_is_case_insensitive_and_reindexes():
    df = pd.DataFrame({"text": ["I love Soccer", "cats", "SOCCER time"]}, index=[5, 6, 7])
    out = filter_by_regex(df, r"\bsoccer\b")
    assert out["text"].tolist() == ["I love Soccer", "SOCCER time"]
    assert out.index.tolist() == [0, 1]
