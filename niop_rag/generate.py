"""Build a context-only prompt and map the model's [n] references back to pages."""

from __future__ import annotations

import re

from niop_rag.models import Citation, Retrieved

NOT_FOUND = "Not found in the NIOP documents."

SYSTEM_PROMPT = f"""You answer questions about the NIOP toll interoperability specification.
Rules:
1. Use only the numbered context passages below. Do not use outside knowledge.
2. Cite every statement with the passage number in square brackets, like [1] or [2][3].
3. If the context does not answer the question, reply exactly: {NOT_FOUND}
4. Be concise and precise; keep field names, file names and codes exactly as written."""

_CITE = re.compile(r"\[(\d+)\]")


def _header(n: int, hit: Retrieved) -> str:
    c = hit.chunk
    where = f"{c.doc}, p.{c.page}" + (f", {c.section}" if c.section else "")
    return f"[{n}] ({where})"


def build_prompt(question: str, hits: list[Retrieved]) -> tuple[str, str]:
    """Return (system, user) messages; passages are numbered from 1 in retrieval order."""
    blocks = [f"{_header(n, h)}\n{h.chunk.text}" for n, h in enumerate(hits, start=1)]
    user = "Context:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user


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
