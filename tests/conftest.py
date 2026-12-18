"""Test doubles: deterministic embedder and scripted LLM, so tests need no network."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from tweet_clustering.embeddings import l2_normalize


class KeywordEmbedder:
    """Puts each text near the axis of the first keyword it contains, plus small hashed noise.
    Texts with no keyword land on a separate axis."""

    name = "fake/keyword"

    def __init__(self, keywords: list[str], dim: int = 16, noise: float = 0.05):
        self.keywords = keywords
        self.dim = dim
        self.noise = noise
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        rows = []
        for t in texts:
            seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(0, self.noise, self.dim)
            hit = next(
                (i for i, k in enumerate(self.keywords) if k in t.lower()), len(self.keywords)
            )
            v[hit % self.dim] += 1.0
            rows.append(v)
        return l2_normalize(np.array(rows))


class ScriptedLLM:
    name = "fake/llm"

    def __init__(self, responder):
        self.responder = responder
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responder(prompt)


@pytest.fixture
def blobs():
    """Three well-separated groups on the unit sphere, 30 points each."""
    rng = np.random.default_rng(0)
    centers = np.eye(3, 8) * 1.0
    x = np.vstack([c + rng.normal(0, 0.08, (30, 8)) for c in centers])
    return l2_normalize(x), np.repeat([0, 1, 2], 30)
