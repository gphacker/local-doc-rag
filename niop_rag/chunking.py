"""Split extracted pages into overlapping, page-bounded chunks with section labels."""

from __future__ import annotations

import re

from niop_rag.models import Chunk, Page

_HEADING = re.compile(r"^\d{1,2}(\.\d+)*\s+[A-Z][^\n]{2,80}$")


def detect_section(line: str) -> str | None:
    """Return the line if it looks like a numbered spec heading, e.g. '4.2 Transaction Data'."""
    stripped = line.strip()
    return stripped if _HEADING.match(stripped) else None


def _headings(text: str) -> list[tuple[int, str]]:
    found, offset = [], 0
    for line in text.splitlines(keepends=True):
        section = detect_section(line)
        if section:
            found.append((offset, section))
        offset += len(line)
    return found


def _windows(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    step, windows, start = size - overlap, [], 0
    while start < len(text):
        windows.append((start, text[start : start + size]))
        if start + size >= len(text):
            break
        start += step
    return windows


def _section_at(headings: list[tuple[int, str]], start: int, carried: str | None) -> str | None:
    current = carried
    for offset, section in headings:
        if offset > start:
            break
        current = section
    return current


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Chunk each page independently; sections carry across pages of the same document."""
    chunks: list[Chunk] = []
    carried: dict[str, str | None] = {}
    for page in pages:
        headings = _headings(page.text)
        before = carried.get(page.doc)
        for i, (start, text) in enumerate(_windows(page.text, size, overlap)):
            if not text.strip():
                continue
            section = _section_at(headings, start, before)
            chunks.append(Chunk(f"{page.doc}:p{page.page}:{i}", page.doc, page.page, section, text))
        carried[page.doc] = headings[-1][1] if headings else before
    return chunks
