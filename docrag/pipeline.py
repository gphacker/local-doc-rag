"""The single question-answering entry point used by the API, CLI and evaluation."""

from __future__ import annotations

import time

from docrag.config import Settings
from docrag.generate import NOT_FOUND, build_prompt, clean_answer, is_not_found, parse_citations
from docrag.llm import LLM
from docrag.models import Answer
from docrag.retrieve import above_threshold, retrieve
from docrag.store import VectorStore

MAX_QUESTION_CHARS = 500


class EmptyIndex(RuntimeError):
    def __init__(self) -> None:
        super().__init__("Index is empty; run ingest first")


def _validate_question(question: str) -> str:
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be blank")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question must be at most {MAX_QUESTION_CHARS} characters")
    return cleaned


def answer_question(question: str, settings: Settings, llm: LLM, store: VectorStore) -> Answer:
    """Retrieve, gate on score, generate, and map citations. Refusals never raise."""
    cleaned = _validate_question(question)
    if store.count() == 0:
        raise EmptyIndex()
    started = time.perf_counter()
    hits = retrieve(cleaned, settings, llm, store)
    context = above_threshold(hits, settings.min_score)

    def done(text: str, reason: str | None, citations=()) -> Answer:
        elapsed = int((time.perf_counter() - started) * 1000)
        return Answer(text, reason is not None, reason, tuple(citations), tuple(hits), elapsed)

    if not context:
        return done(NOT_FOUND, "below_threshold")
    system, user = build_prompt(cleaned, context, settings.domain)
    reply = clean_answer(llm.chat(system, user))
    if is_not_found(reply):
        return done(NOT_FOUND, "model_not_found")
    return done(reply, None, parse_citations(reply, context))
