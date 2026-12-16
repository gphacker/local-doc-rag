"""Embed the question with the same model used at ingest and fetch the nearest chunks."""

from __future__ import annotations

from docrag.config import Settings
from docrag.llm import LLM
from docrag.models import Retrieved
from docrag.store import VectorStore


def retrieve(question: str, settings: Settings, llm: LLM, store: VectorStore) -> list[Retrieved]:
    """Return the top_k most similar chunks, best first, before any threshold is applied."""
    query_vector = llm.embed([question])[0]
    return store.query(query_vector, settings.top_k)


def above_threshold(hits: list[Retrieved], min_score: float) -> list[Retrieved]:
    return [h for h in hits if h.score >= min_score]
