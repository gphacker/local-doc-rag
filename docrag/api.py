"""FastAPI service: /ask, /ingest and /health. Run with:
uvicorn docrag.api:build_default_app --factory
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from docrag.config import Settings, load_settings
from docrag.engines import Engine, build_engine
from docrag.llm import OllamaUnavailable
from docrag.pipeline import MAX_QUESTION_CHARS, EmptyIndex


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def _error(status: int):
    async def handler(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    return handler


def create_app(settings: Settings, engine: Engine) -> FastAPI:
    app = FastAPI(title="local-doc-rag", version="0.1.0")
    app.add_exception_handler(OllamaUnavailable, _error(503))
    app.add_exception_handler(EmptyIndex, _error(409))
    app.add_exception_handler(ValueError, _error(422))
    app.add_exception_handler(FileNotFoundError, _error(400))

    @app.post("/ask")
    def ask(body: AskRequest) -> dict:
        return asdict(engine.ask(body.question))

    @app.post("/ingest")
    def ingest_docs() -> dict:
        pdfs = sorted(settings.data_dir.glob("*.pdf"))
        result = engine.ingest(pdfs)
        return {"chunks": result.chunks, "skipped": [{"file": f, "reason": r} for f, r in result.skipped]}

    @app.get("/health")
    def health() -> dict:
        return {"engine": engine.name, "ollama": engine.health(), "chunks": engine.count()}

    return app


def build_default_app() -> FastAPI:
    settings = load_settings()
    return create_app(settings, build_engine(settings))
