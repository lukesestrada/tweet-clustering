"""Central defaults. Anything here can be overridden by environment variables or CLI flags."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "sentiment140.csv"
PROCESSED_PARQUET = DATA_DIR / "processed" / "tweets.parquet"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42


def _load_dotenv(path: Path) -> None:
    """Minimal .env support (KEY=VALUE lines); real environment variables take precedence."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(PROJECT_ROOT / ".env")

OPENAI_EMBEDDING_MODEL = os.getenv("TC_OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
LOCAL_EMBEDDING_MODEL = os.getenv(
    "TC_LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
LOCAL_DEVICE = os.getenv("TC_LOCAL_DEVICE", "cpu")
CHAT_MODEL = os.getenv("TC_CHAT_MODEL", "gpt-5.4-mini")


def default_backend() -> str:
    """Use OpenAI when a key is available, otherwise fall back to the free local model."""
    explicit = os.getenv("TC_EMBEDDING_BACKEND")
    if explicit:
        return explicit
    return "openai" if os.getenv("OPENAI_API_KEY") else "local"
