"""LangChain version of question answering.

Flow: Chroma similarity search (LangChain) -> score threshold -> LCEL chain
(ChatPromptTemplate | chat model | StrOutputParser) -> the same refusal and citation
rules as the hand-built pipeline, returned as the same Answer type.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from chromadb.errors import ChromaError
from langchain_core.embeddings import Embeddings
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from docrag.config import Settings
from docrag.generate import NOT_FOUND, clean_answer, format_context, is_not_found, parse_citations, system_prompt
from docrag.lc_ingest import lc_ingest, open_store
from docrag.llm import call_ollama
from docrag.models import Answer, Chunk, IngestResult, Retrieved
from docrag.pipeline import EmptyIndex, validate_question
from docrag.retrieve import above_threshold

HUMAN_TEMPLATE = "Context:\n\n{context}\n\nQuestion: {question}"


def build_chain(domain: str, chat_model: Runnable) -> Runnable:
    """LCEL chain: {context, question} -> prompt -> model -> plain string."""
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=system_prompt(domain)), ("human", HUMAN_TEMPLATE)]
    )
    return prompt | chat_model | StrOutputParser()


class LangChainEngine:
    """Same interface as ClassicEngine: ingest, ask, count, health."""

    name = "langchain"

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        chat_model: Runnable,
        health_check: Callable[[], bool],
    ):
        self._settings = settings
        self._embeddings = embeddings
        self._chain = build_chain(settings.domain, chat_model)
        self._health_check = health_check
        self._collection = f"{settings.collection}_lc"

    def _store(self):
        return open_store(self._embeddings, self._settings.db_dir, self._collection)

    def _ollama(self, fn):
        """Run fn, mapping Ollama failures to OllamaUnavailable and index errors to ValueError."""
        try:
            return call_ollama(fn, self._settings.ollama_url)
        except ChromaError as exc:
            raise ValueError(
                f"Vector index error: {exc}. If RAG_EMBED_MODEL changed, run ingest again."
            ) from exc

    def ingest(self, pdf_paths: list[Path]) -> IngestResult:
        s = self._settings
        _, result = self._ollama(
            lambda: lc_ingest(pdf_paths, self._embeddings, s.db_dir, self._collection, s.chunk_size, s.chunk_overlap)
        )
        return result

    def count(self) -> int:
        return self._ollama(lambda: self._store()._collection.count())

    def health(self) -> bool:
        return self._health_check()

    def retrieve(self, question: str) -> list[Retrieved]:
        """Top-k chunks with cosine relevance (1 - distance), best first, before the threshold."""
        pairs = self._ollama(
            lambda: self._store().similarity_search_with_relevance_scores(question, k=self._settings.top_k)
        )
        return [
            Retrieved(Chunk(doc.id or "", doc.metadata["doc"], doc.metadata["page"], None, doc.page_content), score)
            for doc, score in pairs
        ]

    def ask(self, question: str) -> Answer:
        cleaned = validate_question(question)
        if self.count() == 0:
            raise EmptyIndex()
        started = time.perf_counter()
        hits = self.retrieve(cleaned)
        context = above_threshold(hits, self._settings.min_score)

        def done(text: str, reason: str | None, citations=()) -> Answer:
            elapsed = int((time.perf_counter() - started) * 1000)
            return Answer(text, reason is not None, reason, tuple(citations), tuple(hits), elapsed)

        if not context:
            return done(NOT_FOUND, "below_threshold")
        reply = clean_answer(
            self._ollama(lambda: self._chain.invoke({"context": format_context(context), "question": cleaned}))
        )
        if is_not_found(reply):
            return done(NOT_FOUND, "model_not_found")
        return done(reply, None, parse_citations(reply, context))
