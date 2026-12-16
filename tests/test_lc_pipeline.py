"""LangChain engine: retrieve -> threshold -> ChatPromptTemplate | chat model | parser."""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from docrag.config import load_settings
from docrag.lc_ingest import open_store
from docrag.lc_pipeline import LangChainEngine
from docrag.llm import OllamaUnavailable
from docrag.pipeline import EmptyIndex
from test_lc_ingest import BowEmbeddings

DOCS = [
    Document(page_content="STRAN toll transaction file from away agency to home agency",
             metadata={"doc": "NIOP_ICD_v2.0", "page": 7}),
    Document(page_content="SRECON reconciliation file returns posting results",
             metadata={"doc": "NIOP_ICD_v2.0", "page": 9}),
]


def _engine(tmp_path, chat, load=True) -> LangChainEngine:
    settings = load_settings({"RAG_MIN_SCORE": "0.3", "RAG_DB_DIR": str(tmp_path / "db")})
    if load:
        open_store(BowEmbeddings(), settings.db_dir, f"{settings.collection}_lc").add_documents(DOCS)
    return LangChainEngine(settings, BowEmbeddings(), chat, health_check=lambda: True)


def test_answer_maps_citations_to_doc_and_page(tmp_path):
    engine = _engine(tmp_path, FakeListChatModel(responses=["SRECON returns posting results [1]."]))

    answer = engine.ask("SRECON reconciliation posting results")

    assert not answer.refused
    assert answer.answer == "SRECON returns posting results [1]."
    assert [(c.doc, c.page) for c in answer.citations] == [("NIOP_ICD_v2.0", 9)]
    assert answer.retrieved[0].chunk.page == 9


def test_below_threshold_refuses_without_calling_model(tmp_path):
    chat = FakeListChatModel(responses=["should not be used"])
    engine = _engine(tmp_path, chat)

    answer = engine.ask("weather forecast mumbai tomorrow")

    assert answer.refused and answer.refusal_reason == "below_threshold"
    assert chat.i == 0
    assert answer.retrieved  # raw hits are still reported for evaluation


def test_model_not_found_is_a_refusal(tmp_path):
    engine = _engine(tmp_path, FakeListChatModel(responses=["Not found in the provided documents."]))

    answer = engine.ask("SRECON reconciliation posting results")

    assert answer.refused and answer.refusal_reason == "model_not_found"
    assert answer.citations == ()


def test_echoed_passage_headers_are_removed(tmp_path):
    reply = "[1] (NIOP_ICD_v2.0, p.9)\nSRECON returns posting results [1]."
    engine = _engine(tmp_path, FakeListChatModel(responses=[reply]))

    assert engine.ask("SRECON reconciliation posting results").answer == "SRECON returns posting results [1]."


def test_empty_index_raises(tmp_path):
    engine = _engine(tmp_path, FakeListChatModel(responses=["x"]), load=False)

    with pytest.raises(EmptyIndex):
        engine.ask("What is STRAN?")


def test_blank_question_rejected(tmp_path):
    engine = _engine(tmp_path, FakeListChatModel(responses=["x"]))

    with pytest.raises(ValueError):
        engine.ask("   ")


def test_unreachable_ollama_becomes_ollama_unavailable(tmp_path):
    def down(_):
        raise ConnectionError("refused")

    engine = _engine(tmp_path, RunnableLambda(down))

    with pytest.raises(OllamaUnavailable):
        engine.ask("SRECON reconciliation posting results")


def test_count_and_ingest(tmp_path):
    from test_store_ingest import _write_pdf

    engine = _engine(tmp_path, FakeListChatModel(responses=["x"]), load=False)
    _write_pdf(tmp_path / "a.pdf", "Toll posting disposition")

    result = engine.ingest([tmp_path / "a.pdf"])

    assert result.chunks == 1 and engine.count() == 1


def test_embedding_model_change_is_a_clear_value_error(tmp_path):
    from langchain_core.embeddings import DeterministicFakeEmbedding

    _engine(tmp_path, FakeListChatModel(responses=["x"]))  # index built with 64-dim vectors
    settings = load_settings({"RAG_MIN_SCORE": "0.3", "RAG_DB_DIR": str(tmp_path / "db")})
    engine = LangChainEngine(settings, DeterministicFakeEmbedding(size=8), FakeListChatModel(responses=["x"]),
                             health_check=lambda: True)

    with pytest.raises(ValueError, match="ingest"):
        engine.ask("SRECON reconciliation posting results")
