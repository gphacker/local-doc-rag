"""Chroma-backed vector store with cosine similarity scores in [0, 1]."""

from __future__ import annotations

from pathlib import Path

import chromadb

from niop_rag.models import Chunk, Retrieved


class VectorStore:
    def __init__(self, db_dir: Path, collection: str):
        self._client = chromadb.PersistentClient(path=str(db_dir))
        self._name = collection

    def _collection(self):
        return self._client.get_or_create_collection(self._name, metadata={"hnsw:space": "cosine"})

    def replace(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Drop the collection and store exactly these chunks."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if self._name in {c.name for c in self._client.list_collections()}:
            self._client.delete_collection(self._name)
        if not chunks:
            return
        self._collection().add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{"doc": c.doc, "page": c.page, "section": c.section or ""} for c in chunks],
        )

    def query(self, embedding: list[float], k: int) -> list[Retrieved]:
        result = self._collection().query(query_embeddings=[embedding], n_results=k)
        hits = []
        for cid, text, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            chunk = Chunk(cid, meta["doc"], int(meta["page"]), meta["section"] or None, text)
            hits.append(Retrieved(chunk, 1.0 - dist))
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def count(self) -> int:
        return self._collection().count()
