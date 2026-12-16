"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


ENGINES = ("classic", "langchain")


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    chat_model: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float
    data_dir: Path
    db_dir: Path
    collection: str
    domain: str
    engine: str = "classic"


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    """Build Settings from env vars; raise ValueError on inconsistent values."""
    settings = Settings(
        ollama_url=env.get("OLLAMA_URL", "http://localhost:11434"),
        chat_model=env.get("RAG_CHAT_MODEL", "llama3.2:3b"),
        embed_model=env.get("RAG_EMBED_MODEL", "nomic-embed-text"),
        chunk_size=int(env.get("RAG_CHUNK_SIZE", "800")),
        chunk_overlap=int(env.get("RAG_CHUNK_OVERLAP", "150")),
        top_k=int(env.get("RAG_TOP_K", "5")),
        min_score=float(env.get("RAG_MIN_SCORE", "0.45")),
        data_dir=Path(env.get("RAG_DATA_DIR", "data")),
        db_dir=Path(env.get("RAG_DB_DIR", ".chroma")),
        collection=env.get("RAG_COLLECTION", "docs"),
        domain=env.get("RAG_DOMAIN", "the provided documents").strip() or "the provided documents",
        engine=env.get("RAG_ENGINE", "classic").strip().lower(),
    )
    _validate(settings)
    return settings


def _validate(s: Settings) -> None:
    if s.chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {s.chunk_size}")
    if not 0 <= s.chunk_overlap < s.chunk_size:
        raise ValueError(
            f"chunk_overlap must be in [0, chunk_size), got {s.chunk_overlap} with size {s.chunk_size}"
        )
    if s.top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {s.top_k}")
    if s.engine not in ENGINES:
        raise ValueError(f"RAG_ENGINE must be one of {', '.join(ENGINES)}, got {s.engine!r}")
    if not 0.0 <= s.min_score <= 1.0:
        raise ValueError(f"min_score must be in [0, 1], got {s.min_score}")
