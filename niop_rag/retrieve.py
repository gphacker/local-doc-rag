"""Embed the question with the same model used at ingest and fetch the nearest chunks."""

from __future__ import annotations

from niop_rag.config import Settings
from niop_rag.llm import LLM
from niop_rag.models import Retrieved
from niop_rag.store import VectorStore


def retrieve(question: str, settings: Settings, llm: LLM, store: VectorStore) -> list[Retrieved]:
    """Return the top_k most similar chunks, best first, before any threshold is applied."""
    query_vector = llm.embed([question])[0]
    return store.query(query_vector, settings.top_k)


def above_threshold(hits: list[Retrieved], min_score: float) -> list[Retrieved]:
    return [h for h in hits if h.score >= min_score]
