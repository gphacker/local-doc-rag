"""Ingest PDFs: extract, chunk, embed and replace the vector collection."""

from __future__ import annotations

from pathlib import Path

from niop_rag.chunking import chunk_pages
from niop_rag.config import Settings
from niop_rag.llm import LLM
from niop_rag.pdf import extract_pages
from niop_rag.store import VectorStore

BATCH_SIZE = 32


def ingest(pdf_paths: list[Path], settings: Settings, llm: LLM, store: VectorStore) -> int:
    """Rebuild the index from the given PDFs and return the number of chunks stored."""
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs to ingest; run scripts/download_docs.sh into {settings.data_dir}/")
    pages = [page for path in sorted(pdf_paths) for page in extract_pages(path)]
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    embeddings: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        embeddings.extend(llm.embed([c.text for c in chunks[start : start + BATCH_SIZE]]))
    store.replace(chunks, embeddings)
    return len(chunks)
