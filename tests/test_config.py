from pathlib import Path

import pytest

from niop_rag.config import load_settings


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
    assert s.collection == "niop"


def test_env_overrides():
    assert load_settings({"NIOP_TOP_K": "3"}).top_k == 3


def test_rejects_overlap_ge_size():
    with pytest.raises(ValueError):
        load_settings({"NIOP_CHUNK_SIZE": "100", "NIOP_CHUNK_OVERLAP": "100"})


def test_rejects_min_score_above_one():
    with pytest.raises(ValueError):
        load_settings({"NIOP_MIN_SCORE": "1.5"})
