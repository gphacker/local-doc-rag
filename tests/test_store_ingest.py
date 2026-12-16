import pytest

from niop_rag.config import load_settings
from niop_rag.ingest import ingest
from niop_rag.models import Chunk


def _chunks():
    return [
        Chunk("ICD:p1:0", "ICD", 1, "4.2 STRAN", "STRAN toll transaction record sent by the away agency"),
        Chunk("ICD:p2:0", "ICD", 2, "5.1 SRECON", "SRECON reconciliation results returned to the away agency"),
    ]


def test_replace_then_count(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    assert store.count() == 2


def test_query_ranks_matching_chunk_first(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    hits = store.query(fake_llm.embed(["reconciliation"])[0], k=2)
    assert hits[0].chunk.chunk_id == "ICD:p2:0"
    assert hits[0].chunk.section == "5.1 SRECON"
    assert 0 < hits[0].score <= 1
    assert hits[0].score >= hits[1].score


def test_replace_is_idempotent(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    store.replace(chunks[:1], fake_llm.embed([chunks[0].text]))
    assert store.count() == 1


def test_ingest_requires_pdfs(store, fake_llm):
    with pytest.raises(FileNotFoundError):
        ingest([], load_settings({}), fake_llm, store)
