"""Frozen topic patterns for evaluation.

These are the exact regexes GPT generated in the original project's report for its four test
topics. They are fixed here, not regenerated, so every evaluation run sees the same tweets.
``eval_set_hash`` fingerprints the matched tweet ids so a changed eval set is noticed.
"""

from __future__ import annotations

import hashlib

import pandas as pd

TOPICS: dict[str, str] = {
    "iran election": (
        r"(?i)\b(iran\s*election|election\s*in\s*iran|presidential\s*election\s*in\s*iran"
        r"|vote\s*in\s*iran|iranian\s*presidency|iranian\s*voting|election\s*result\s*in\s*iran"
        r"|iran\s*vote\s*count|iran\s*ballot\s*count|iran\s*political\s*race)\b"
    ),
    "financial crisis": (
        r"(?i)\b(financial\s?crises?|economic\s?meltdown|stock\s?market\s?crash|bank\s?collapse"
        r"|housing\s?bubble|credit\s?crunch|recession)\b"
    ),
    "obama": (
        r"(?i)\b(obama|obamas|barrackobama|barackobamas|potus|presidentobama|barack|obamaday"
        r"|obamamania|obamalove)\b"
    ),
    "soccer": (
        r"(?i)\b(soccer|footy|football|futbol|soccerball|fútbol|soccer game|soccer match"
        r"|soccer season|soccer team|soccer player)\b"
    ),
}


def eval_set_hash(subset: pd.DataFrame) -> str:
    ids = ",".join(str(i) for i in sorted(subset["id"].tolist()))
    return hashlib.sha256(ids.encode()).hexdigest()[:16]
