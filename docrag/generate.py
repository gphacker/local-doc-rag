"""Build a context-only prompt and map the model's [n] references back to pages."""

from __future__ import annotations

import re

from docrag.models import Citation, Retrieved

NOT_FOUND = "Not found in the provided documents."

SYSTEM_TEMPLATE = """You answer questions about {domain}.
Rules:
1. Use only the numbered context passages below. Do not use outside knowledge.
2. Cite every statement with the passage number in square brackets, like [1] or [2][3].
3. If the context does not answer the question, reply exactly: {not_found}
4. Be concise and precise; keep field names, file names and codes exactly as written.
5. Do not copy the passage headers (the lines in parentheses) into your answer."""

_CITE = re.compile(r"\[(\d+)\]")
_ECHOED_HEADER = re.compile(r"^\s*(\[\d+\]\s*)+\([^)]*p\.\d+[^)]*\)[\s\[\]\d]*$")


def _header(n: int, hit: Retrieved) -> str:
    c = hit.chunk
    where = f"{c.doc}, p.{c.page}" + (f", {c.section}" if c.section else "")
    return f"[{n}] ({where})"


def format_context(hits: list[Retrieved]) -> str:
    """Numbered passages, each under a '[n] (doc, p.N, section)' header, numbered from 1."""
    return "\n\n".join(f"{_header(n, h)}\n{h.chunk.text}" for n, h in enumerate(hits, start=1))


def build_prompt(question: str, hits: list[Retrieved], domain: str) -> tuple[str, str]:
    """Return (system, user) messages; passages are numbered from 1 in retrieval order."""
    user = f"Context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return system_prompt(domain), user


def system_prompt(domain: str) -> str:
    return SYSTEM_TEMPLATE.format(domain=domain, not_found=NOT_FOUND)


def parse_citations(answer: str, hits: list[Retrieved]) -> tuple[Citation, ...]:
    """Distinct, valid [n] references in first-appearance order; invalid numbers are dropped."""
    seen: list[int] = []
    for match in _CITE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(hits) and n not in seen:
            seen.append(n)
    return tuple(
        Citation(n, hits[n - 1].chunk.doc, hits[n - 1].chunk.page, hits[n - 1].chunk.section)
        for n in seen
    )


def is_not_found(answer: str) -> bool:
    return answer.strip().lower().startswith(NOT_FOUND.rstrip(".").lower())


def clean_answer(answer: str) -> str:
    """Drop lines where the model echoed a passage header such as '[2] (doc, p.33, 6.7 ...)'."""
    kept = [line for line in answer.splitlines() if not _ECHOED_HEADER.match(line)]
    return "\n".join(kept).strip()


def unique_sources(citations: tuple[Citation, ...]) -> tuple[Citation, ...]:
    """First citation per (doc, page), for display; two chunks of one page are one source."""
    seen: set[tuple[str, int]] = set()
    unique = []
    for c in citations:
        if (c.doc, c.page) not in seen:
            seen.add((c.doc, c.page))
            unique.append(c)
    return tuple(unique)
