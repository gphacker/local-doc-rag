"""Two interchangeable RAG engines behind one interface, chosen by RAG_ENGINE or --engine.

classic   - hand-built pipeline (docrag.pipeline), collection RAG_COLLECTION
langchain - LangChain pipeline (docrag.lc_pipeline), collection RAG_COLLECTION + "_lc"
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from docrag.config import Settings
from docrag.ingest import ingest
from docrag.llm import LLM, OllamaClient
from docrag.models import Answer, IngestResult
from docrag.pipeline import answer_question
from docrag.store import VectorStore


class Engine(Protocol):
    name: str

    def ingest(self, pdf_paths: list[Path]) -> IngestResult: ...

    def ask(self, question: str) -> Answer: ...

    def count(self) -> int: ...

    def health(self) -> bool: ...


class ClassicEngine:
    """The original hand-built pipeline, unchanged, behind the Engine interface."""

    name = "classic"

    def __init__(self, settings: Settings, llm: LLM, store: VectorStore):
        self._settings = settings
        self._llm = llm
        self._store = store

    def ingest(self, pdf_paths: list[Path]) -> IngestResult:
        return ingest(pdf_paths, self._settings, self._llm, self._store)

    def ask(self, question: str) -> Answer:
        return answer_question(question, self._settings, self._llm, self._store)

    def count(self) -> int:
        return self._store.count()

    def health(self) -> bool:
        return self._llm.health()


def build_engine(settings: Settings) -> Engine:
    """Build the engine named by settings.engine, wired to the local Ollama server."""
    client = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    if settings.engine == "classic":
        return ClassicEngine(settings, client, VectorStore(settings.db_dir, settings.collection))

    from langchain_ollama import ChatOllama, OllamaEmbeddings

    from docrag.lc_pipeline import LangChainEngine

    return LangChainEngine(
        settings,
        OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url),
        ChatOllama(model=settings.chat_model, base_url=settings.ollama_url, temperature=0),
        health_check=client.health,
    )
