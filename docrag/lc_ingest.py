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


def lc_ingest(
    pdf_paths: list[Path],
    embeddings: Embeddings,
    persist_dir: Path,
    collection: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[Chroma, IngestResult]:
    """Rebuild the LangChain collection from the given PDFs, skipping unreadable files."""
    if not pdf_paths:
        raise FileNotFoundError("No PDFs to ingest; put your PDF files in the data folder.")
    pages, skipped = _extract_all(pdf_paths)
    chunks = split_documents(pages_to_documents(pages), chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError("No text could be extracted. Scanned PDFs need OCR first.")
    open_store(embeddings, persist_dir, collection).delete_collection()
    store = open_store(embeddings, persist_dir, collection)
    store.add_documents(chunks)
    return store, IngestResult(len(chunks), tuple(skipped))
