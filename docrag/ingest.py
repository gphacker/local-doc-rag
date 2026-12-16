"""Ingest PDFs: extract, chunk, embed and replace the vector collection."""

from __future__ import annotations

from pathlib import Path

from docrag.chunking import chunk_pages
from docrag.config import Settings
from docrag.llm import LLM
from docrag.pdf import extract_pages
from docrag.store import VectorStore

BATCH_SIZE = 32


def ingest(pdf_paths: list[Path], settings: Settings, llm: LLM, store: VectorStore) -> int:
    """Rebuild the index from the given PDFs and return the number of chunks stored."""
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs to ingest; put your PDF files in {settings.data_dir}/")
    pages = [page for path in sorted(pdf_paths) for page in extract_pages(path)]
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    embeddings: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        embeddings.extend(llm.embed([c.text for c in chunks[start : start + BATCH_SIZE]]))
    store.replace(chunks, embeddings)
    return len(chunks)
