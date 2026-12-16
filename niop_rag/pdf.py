"""Extract page text and tables from PDFs with pdfplumber."""

from __future__ import annotations

from pathlib import Path

import pdfplumber

from niop_rag.models import Page


def _table_lines(table: list[list[str | None]]) -> list[str]:
    return [" | ".join((cell or "").strip() for cell in row) for row in table if any(row)]


def extract_pages(pdf_path: Path) -> list[Page]:
    """Return one Page per PDF page with text; table rows are appended as 'a | b | c' lines."""
    pages: list[Page] = []
    with pdfplumber.open(pdf_path) as pdf:
        for number, raw in enumerate(pdf.pages, start=1):
            parts = [raw.extract_text() or ""]
            for table in raw.extract_tables():
                parts.extend(_table_lines(table))
            text = "\n".join(parts).strip()
            if text:
                pages.append(Page(pdf_path.stem, number, text))
    return pages
