"""Text embedders (OpenAI or local sentence-transformers) with an on-disk cache.

All embedders return L2-normalised float32 rows, so dot product == cosine similarity and
Euclidean k-means on the output behaves like spherical (cosine) k-means.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class OpenAIEmbedder:
    """Batched OpenAI embeddings. Batching avoids the per-request input limits that broke the
    original unbatched version once a topic matched thousands of tweets."""

    def __init__(
        self, model: str = config.OPENAI_EMBEDDING_MODEL, batch_size: int = 512, client=None
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(max_retries=5)
        self.client = client
        self.name = f"openai/{model}"
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            response = self.client.embeddings.create(input=batch, model=self.model)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return l2_normalize(np.array(rows))


class LocalEmbedder:
    """Free, offline sentence-transformers model. Needs ``uv sync --extra local``."""

    def __init__(self, model: str = config.LOCAL_EMBEDDING_MODEL, batch_size: int = 256):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "The local backend needs sentence-transformers: run `uv sync --extra local`."
            ) from exc
        # CPU by default: reproducible, and Apple's MPS backend fails on some macOS versions.
        self._model = SentenceTransformer(model, device=config.LOCAL_DEVICE)
        self.name = f"local/{model}"
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
        )
        return l2_normalize(vectors)


class CachedEmbedder:
    """Wraps an embedder and caches vectors by (model, sha1(text)) in one ``.npz`` per model.

    Re-running an analysis then costs nothing, and the vectors behind a reported number stay
    the same between runs."""

    def __init__(self, inner: Embedder, cache_dir: str | Path = config.CACHE_DIR):
        self.inner = inner
        self.name = inner.name
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", inner.name)
        self.path = Path(cache_dir) / f"embeddings_{safe}.npz"
        self._store: dict[str, np.ndarray] = {}
        if self.path.exists():
            with np.load(self.path) as data:
                self._store = dict(zip(data["keys"].tolist(), data["vectors"], strict=True))

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._store))
        if missing:
            first_text = {}
            for k, t in zip(keys, texts, strict=True):
                first_text.setdefault(k, t)
            vectors = self.inner.embed([first_text[k] for k in missing])
            self._store.update(zip(missing, vectors, strict=True))
            self._save()
        return np.stack([self._store[k] for k in keys]).astype(np.float32)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._store.keys()))
        vectors = np.stack(list(self._store.values()))
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=keys, vectors=vectors)
        tmp.replace(self.path)


def make_embedder(backend: str | None = None, cache: bool = True) -> Embedder:
    backend = backend or config.default_backend()
    if backend == "openai":
        embedder: Embedder = OpenAIEmbedder()
    elif backend == "local":
        embedder = LocalEmbedder()
    else:
        raise ValueError(f"Unknown embedding backend {backend!r}; use 'openai' or 'local'.")
    return CachedEmbedder(embedder) if cache else embedder
