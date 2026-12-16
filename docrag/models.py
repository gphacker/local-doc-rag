"""Immutable domain types passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    doc: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc: str
    page: int
    section: str | None
    text: str


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    n: int
    doc: str
    page: int
    section: str | None


@dataclass(frozen=True)
class Answer:
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: tuple[Citation, ...]
    retrieved: tuple[Retrieved, ...]
    latency_ms: int


@dataclass(frozen=True)
class IngestResult:
    chunks: int
    skipped: tuple[tuple[str, str], ...]  # (file name, reason)
