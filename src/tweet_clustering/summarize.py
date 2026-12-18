"""Plain-language cluster summaries.

The original pipeline asked the model to write "a single tweet" capturing the cluster. The
outputs came back as upbeat tweets with hashtags and emoji, which hid the content and (as in
the original Obama cluster 2) sometimes flipped the sentiment. This prompt asks for neutral,
analytic prose and a short label instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .llm import ChatModel

SUMMARY_PROMPT = """You are helping an analyst understand a group of tweets that a clustering \
algorithm put together. The tweets below are a sample from the group: the ones closest to the \
group's centre first, then a random selection from the rest.

Tweets:
{tweets}

Summarise what this group of tweets is saying, for someone who has not read them.
- Write 2-3 sentences of neutral, third-person prose (for example "Users in this group ...").
- State what the tweets are about and the prevailing sentiment or stance. If sentiment is mixed \
or negative, say so; do not soften it.
- Mention concrete specifics that set this group apart (events, names, recurring phrases).
- Do not write in the style of a tweet: no hashtags, emoji or first-person voice.
- Only describe what is in the tweets; do not add outside facts.

Then, on its own final line, write "Label: " followed by a 2-5 word label for the group."""


@dataclass
class ClusterSummary:
    label: str
    summary: str


def sample_for_summary(
    ranked_members: np.ndarray, n_central: int = 10, n_random: int = 10, seed: int = 42
) -> np.ndarray:
    """The ``n_central`` members closest to the centroid plus ``n_random`` others, so the
    summary covers the cluster's spread and not only its centre."""
    central = ranked_members[:n_central]
    rest = ranked_members[n_central:]
    rng = np.random.default_rng(seed)
    extra = rng.choice(rest, size=min(n_random, len(rest)), replace=False) if len(rest) else rest
    return np.concatenate([central, extra]).astype(int)


def build_prompt(tweets: list[str]) -> str:
    lines = "\n".join(f"- {' '.join(t.split())}" for t in tweets)
    return SUMMARY_PROMPT.format(tweets=lines)


def parse_summary(raw: str) -> ClusterSummary:
    match = re.search(r"^\s*\**label\**\s*:\s*(.+?)\s*$", raw, flags=re.IGNORECASE | re.MULTILINE)
    label = match.group(1).strip(" *\"'") if match else ""
    body = raw[: match.start()] if match else raw
    return ClusterSummary(label=label, summary=" ".join(body.split()))


def summarize_cluster(tweets: list[str], llm: ChatModel) -> ClusterSummary:
    return parse_summary(llm.complete(build_prompt(tweets)))
