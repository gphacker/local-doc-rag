"""FastAPI service: /ask, /ingest and /health. Run with:
uvicorn docrag.api:build_default_app --factory
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from docrag.config import Settings, load_settings
from docrag.ingest import ingest
from docrag.llm import LLM, OllamaClient, OllamaUnavailable
from docrag.pipeline import MAX_QUESTION_CHARS, EmptyIndex, answer_question
from docrag.store import VectorStore


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def _error(status: int):
    async def handler(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    return handler


def create_app(settings: Settings, llm: LLM, store: VectorStore) -> FastAPI:
    app = FastAPI(title="local-doc-rag", version="0.1.0")
    app.add_exception_handler(OllamaUnavailable, _error(503))
    app.add_exception_handler(EmptyIndex, _error(409))
    app.add_exception_handler(ValueError, _error(422))
    app.add_exception_handler(FileNotFoundError, _error(400))

    @app.post("/ask")
    def ask(body: AskRequest) -> dict:
        return asdict(answer_question(body.question, settings, llm, store))

    @app.post("/ingest")
    def ingest_docs() -> dict:
        pdfs = sorted(settings.data_dir.glob("*.pdf"))
        result = ingest(pdfs, settings, llm, store)
        return {"chunks": result.chunks, "skipped": [{"file": f, "reason": r} for f, r in result.skipped]}

    @app.get("/health")
    def health() -> dict:
        return {"ollama": llm.health(), "chunks": store.count()}

    return app


def build_default_app() -> FastAPI:
    settings = load_settings()
    llm = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    return create_app(settings, llm, VectorStore(settings.db_dir, settings.collection))
