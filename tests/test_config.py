from pathlib import Path

import pytest

from docrag.config import load_settings


def test_defaults():
    s = load_settings({})
    assert s.chat_model == "llama3.2:3b"
    assert s.embed_model == "nomic-embed-text"
    assert s.chunk_size == 800
    assert s.chunk_overlap == 150
    assert s.top_k == 5
    assert s.min_score == 0.45
    assert s.ollama_url == "http://localhost:11434"
    assert s.data_dir == Path("data")
    assert s.db_dir == Path(".chroma")
    assert s.collection == "docs"


def test_env_overrides():
    assert load_settings({"RAG_TOP_K": "3"}).top_k == 3


def test_rejects_overlap_ge_size():
    with pytest.raises(ValueError):
        load_settings({"RAG_CHUNK_SIZE": "100", "RAG_CHUNK_OVERLAP": "100"})


def test_rejects_min_score_above_one():
    with pytest.raises(ValueError):
        load_settings({"RAG_MIN_SCORE": "1.5"})


def test_domain_default_and_override():
    assert load_settings({}).domain == "the provided documents"
    assert load_settings({"RAG_DOMAIN": "the NIOP toll specification"}).domain == "the NIOP toll specification"
    assert load_settings({}).collection == "docs"


def test_engine_defaults_to_classic():
    assert load_settings({}).engine == "classic"


def test_engine_accepts_langchain():
    assert load_settings({"RAG_ENGINE": "LangChain"}).engine == "langchain"


def test_rejects_unknown_engine():
    with pytest.raises(ValueError, match="RAG_ENGINE"):
        load_settings({"RAG_ENGINE": "llamaindex"})
