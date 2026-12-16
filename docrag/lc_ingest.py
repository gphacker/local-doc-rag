"""LangChain version of ingestion: same PDFs, LangChain splitter, embeddings and vector store.

PDF text extraction reuses docrag.pdf (pdfplumber, tables kept as "a | b | c" rows) so both
pipelines index identical text and the evaluation compares only what LangChain changes.
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from docrag.ingest import _extract_all
from docrag.models import IngestResult, Page

COSINE = {"hnsw": {"space": "cosine"}}
BATCH_SIZE = 32


def pages_to_documents(pages: list[Page]) -> list[Document]:
    """One LangChain Document per PDF page, tagged with its source doc and page number."""
    return [Document(page_content=p.text, metadata={"doc": p.doc, "page": p.page}) for p in pages]


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split each page separately so a chunk never mixes text from two pages."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def open_store(embeddings: Embeddings, persist_dir: Path, collection: str) -> Chroma:
    """Open (or create) the persistent LangChain-managed Chroma collection."""
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_configuration=COSINE,
    )


def embed_in_batches(embeddings: Embeddings, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embed in fixed-size requests so a large corpus never goes to Ollama in one call."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(texts[start : start + batch_size]))
    return vectors


def chunk_ids(chunks: list[Document]) -> list[str]:
    """Stable ids "<doc>:p<page>:<n>", numbered per page, matching the classic engine."""
    counts: dict[tuple[str, int], int] = {}
    ids = []
    for c in chunks:
        key = (c.metadata["doc"], c.metadata["page"])
        ids.append(f"{key[0]}:p{key[1]}:{counts.get(key, 0)}")
        counts[key] = counts.get(key, 0) + 1
    return ids


def lc_ingest(
    pdf_paths: list[Path],
    embeddings: Embeddings,
    persist_dir: Path,
    collection: str,
    chunk_size: int,
    chunk_overlap: int,
    batch_size: int = BATCH_SIZE,
) -> tuple[Chroma, IngestResult]:
    """Rebuild the LangChain collection from the given PDFs, skipping unreadable files.

    Every chunk is embedded before the old collection is touched, so a failed embedding
    call (Ollama down, model missing) leaves the previous index in place.
    """
    if not pdf_paths:
        raise FileNotFoundError("No PDFs to ingest; put your PDF files in the data folder.")
    pages, skipped = _extract_all(pdf_paths)
    chunks = split_documents(pages_to_documents(pages), chunk_size, chunk_overlap)
    if not chunks:
        names = ", ".join(name for name, _ in skipped) or "all files"
        raise ValueError(f"No text could be extracted (unreadable: {names}). Scanned PDFs need OCR first.")
    vectors = embed_in_batches(embeddings, [c.page_content for c in chunks], batch_size)
    open_store(embeddings, persist_dir, collection).delete_collection()
    store = open_store(embeddings, persist_dir, collection)
    # Chroma.add_documents would embed everything again in one request; the underlying
    # collection accepts the vectors computed above.
    store._collection.add(
        ids=chunk_ids(chunks),
        embeddings=vectors,
        documents=[c.page_content for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    return store, IngestResult(len(chunks), tuple(skipped))
