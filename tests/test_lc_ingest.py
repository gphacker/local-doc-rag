"""LangChain ingestion: pages -> Documents -> split -> Chroma via LangChain."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from docrag.lc_ingest import lc_ingest, pages_to_documents, split_documents
from docrag.models import Page
from conftest import _bow_vector
from test_store_ingest import _write_pdf


class BowEmbeddings(Embeddings):
    """Deterministic LangChain Embeddings stand-in (no Ollama needed)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_bow_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _bow_vector(text)


def test_pages_become_documents_with_doc_and_page_metadata():
    pages = [Page("ICD", 3, "Posting disposition P means posted.")]

    docs = pages_to_documents(pages)

    assert docs == [
        Document(page_content="Posting disposition P means posted.", metadata={"doc": "ICD", "page": 3})
    ]


def test_split_keeps_page_metadata_and_respects_chunk_size():
    long_text = " ".join(f"word{i}" for i in range(400))
    docs = [Document(page_content=long_text, metadata={"doc": "ICD", "page": 7})]

    chunks = split_documents(docs, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["doc"] == "ICD" and c.metadata["page"] == 7 for c in chunks)


def test_split_never_merges_text_across_pages():
    docs = [
        Document(page_content="alpha " * 10, metadata={"doc": "ICD", "page": 1}),
        Document(page_content="beta " * 10, metadata={"doc": "ICD", "page": 2}),
    ]

    chunks = split_documents(docs, chunk_size=800, chunk_overlap=150)

    assert [c.metadata["page"] for c in chunks] == [1, 2]


def test_lc_ingest_indexes_pdfs_and_reports_skipped(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_pdf(data / "good.pdf", "Toll transaction posting disposition")
    (data / "broken.pdf").write_bytes(b"not a pdf")

    store, result = lc_ingest(
        sorted(data.glob("*.pdf")),
        BowEmbeddings(),
        persist_dir=tmp_path / "db",
        collection="docs_lc",
        chunk_size=800,
        chunk_overlap=150,
    )

    assert result.chunks == 1
    assert [name for name, _ in result.skipped] == ["broken.pdf"]
    hit = store.similarity_search("posting disposition", k=1)[0]
    assert hit.metadata == {"doc": "good", "page": 1}


def test_lc_ingest_replaces_previous_index(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_pdf(data / "a.pdf", "first version")
    kwargs = dict(persist_dir=tmp_path / "db", collection="docs_lc", chunk_size=800, chunk_overlap=150)

    lc_ingest([data / "a.pdf"], BowEmbeddings(), **kwargs)
    store, _ = lc_ingest([data / "a.pdf"], BowEmbeddings(), **kwargs)

    assert len(store.get()["ids"]) == 1


def test_lc_ingest_without_pdfs_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        lc_ingest([], BowEmbeddings(), tmp_path / "db", "docs_lc", 800, 150)


class DownEmbeddings(Embeddings):
    def embed_documents(self, texts):
        raise ConnectionError("ollama down")

    def embed_query(self, text):
        raise ConnectionError("ollama down")


class RecordingEmbeddings(BowEmbeddings):
    def __init__(self):
        self.batch_sizes = []

    def embed_documents(self, texts):
        self.batch_sizes.append(len(texts))
        return super().embed_documents(texts)


def test_failed_embedding_keeps_the_previous_index(tmp_path):
    _write_pdf(tmp_path / "a.pdf", "first version")
    kwargs = dict(persist_dir=tmp_path / "db", collection="docs_lc", chunk_size=800, chunk_overlap=150)
    lc_ingest([tmp_path / "a.pdf"], BowEmbeddings(), **kwargs)

    with pytest.raises(ConnectionError):
        lc_ingest([tmp_path / "a.pdf"], DownEmbeddings(), **kwargs)

    from docrag.lc_ingest import open_store
    assert len(open_store(BowEmbeddings(), tmp_path / "db", "docs_lc").get()["ids"]) == 1


def test_embeddings_are_requested_in_batches(tmp_path):
    for i in range(3):
        _write_pdf(tmp_path / f"p{i}.pdf", "posting " * 120)
    recorder = RecordingEmbeddings()

    _, result = lc_ingest(sorted(tmp_path.glob("*.pdf")), recorder, tmp_path / "db", "docs_lc", 100, 20, batch_size=4)

    assert result.chunks > 4
    assert max(recorder.batch_sizes) <= 4
    assert sum(recorder.batch_sizes) == result.chunks


def test_chunk_ids_are_stable_doc_page_index(tmp_path):
    _write_pdf(tmp_path / "a.pdf", "posting disposition")

    store, _ = lc_ingest([tmp_path / "a.pdf"], BowEmbeddings(), tmp_path / "db", "docs_lc", 800, 150)

    assert store.get()["ids"] == ["a:p1:0"]
