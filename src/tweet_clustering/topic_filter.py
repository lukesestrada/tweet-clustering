"""Cut the corpus down to one topic with a regular expression, optionally written by an LLM."""

from __future__ import annotations

import re

import pandas as pd

from .llm import ChatModel

REGEX_PROMPT = """You are an expert in information retrieval. I want to find tweets about a topic \
using one regular expression.

Write a single case-insensitive Python regular expression that matches tweets about this topic:

Topic: "{topic}"

Requirements:
- Match variations, plural forms, common synonyms, abbreviations and hashtags for the topic.
- Prefer precision: avoid short or ambiguous words that would match many unrelated tweets.
- Use standard Python `re` syntax with single backslashes (for example \\b, not \\\\b).
- Return only the raw pattern on one line: no explanation, quotes or code fences.

Example output: \\b(politics|political|politicians?|#politics)\\b"""


class RegexGenerationError(ValueError):
    pass


def clean_regex(raw: str) -> str:
    """Strip the wrapping LLMs sometimes add (code fences, quotes, a 'Regex:' prefix) and
    check that the pattern compiles."""
    text = raw.strip()
    fenced = re.search(r"```(?:\w+)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    text = text.splitlines()[0].strip() if text else text
    text = re.sub(r"^(regex|pattern)\s*:\s*", "", text, flags=re.IGNORECASE)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "`'\"":
        text = text[1:-1]
    if text.startswith("r'") or text.startswith('r"'):
        text = text[2:-1]
    if not text:
        raise RegexGenerationError("empty pattern")
    try:
        re.compile(text)
    except re.error as exc:
        raise RegexGenerationError(f"pattern does not compile: {exc}") from exc
    return text


def generate_topic_regex(topic: str, llm: ChatModel, attempts: int = 3) -> str:
    """Ask the LLM for a topic regex, retrying with the error message if it doesn't compile."""
    prompt = REGEX_PROMPT.format(topic=topic)
    last_error = None
    for _ in range(attempts):
        raw = llm.complete(prompt)
        try:
            return clean_regex(raw)
        except RegexGenerationError as exc:
            last_error = exc
            prompt = (
                REGEX_PROMPT.format(topic=topic)
                + f"\n\nYour previous answer {raw!r} was invalid ({exc}). Try again."
            )
    raise RegexGenerationError(f"no valid regex after {attempts} attempts: {last_error}")


def filter_by_regex(df: pd.DataFrame, pattern: str, text_col: str = "text") -> pd.DataFrame:
    """Rows whose text matches ``pattern`` (case-insensitive), with a fresh index."""
    rx = re.compile(pattern, flags=re.IGNORECASE)
    mask = df[text_col].map(lambda t: rx.search(t) is not None).astype(bool)
    return df.loc[mask].reset_index(drop=True)
