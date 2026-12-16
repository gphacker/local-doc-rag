"""Ingest PDFs: extract, chunk, embed and replace the vector collection."""

from __future__ import annotations

from pathlib import Path

from docrag.chunking import chunk_pages
from docrag.config import Settings
from docrag.llm import LLM
from docrag.models import IngestResult, Page
from docrag.pdf import extract_pages
from docrag.store import VectorStore

BATCH_SIZE = 32


def _extract_all(pdf_paths: list[Path]) -> tuple[list[Page], list[tuple[str, str]]]:
    """Extract every readable PDF; unreadable ones (corrupt, encrypted, not a PDF) are skipped."""
    pages: list[Page] = []
    skipped: list[tuple[str, str]] = []
    for path in sorted(pdf_paths):
        try:
            pages.extend(extract_pages(path))
        except Exception as exc:  # pdfplumber/pdfminer raise many unrelated types
            skipped.append((path.name, f"{type(exc).__name__}: {exc}".strip()))
    return pages, skipped


def ingest(pdf_paths: list[Path], settings: Settings, llm: LLM, store: VectorStore) -> IngestResult:
    """Rebuild the index from the given PDFs, skipping files that cannot be read."""
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs to ingest; put your PDF files in {settings.data_dir}/")
    pages, skipped = _extract_all(pdf_paths)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        names = ", ".join(name for name, _ in skipped) or "all files"
        raise ValueError(
            f"No text could be extracted (unreadable: {names}). Scanned PDFs need OCR first."
        )
    embeddings: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        embeddings.extend(llm.embed([c.text for c in chunks[start : start + BATCH_SIZE]]))
    store.replace(chunks, embeddings)
    return IngestResult(len(chunks), tuple(skipped))
