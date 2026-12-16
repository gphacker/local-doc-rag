import pytest

from conftest import FakeLLM
from niop_rag.config import load_settings
from niop_rag.models import Chunk
from niop_rag.pipeline import EmptyIndex, answer_question

SETTINGS = load_settings({"NIOP_MIN_SCORE": "0.3"})


def _load(store, llm):
    chunks = [
        Chunk("ICD:p7:0", "NIOP_ICD_v2.0", 7, "4.2 STRAN", "STRAN toll transaction file from away agency to home agency"),
        Chunk("ICD:p9:0", "NIOP_ICD_v2.0", 9, "5.1 SRECON", "SRECON reconciliation file returns posting results"),
    ]
    store.replace(chunks, llm.embed([c.text for c in chunks]))


def test_below_threshold_refuses_without_calling_chat(store):
    llm = FakeLLM(reply="should not be used")
    _load(store, llm)
    answer = answer_question("weather forecast mumbai tomorrow", SETTINGS, llm, store)
    assert answer.refused and answer.refusal_reason == "below_threshold"
    assert llm.chat_calls == 0
    assert answer.citations == ()


def test_model_not_found_refuses(store):
    llm = FakeLLM(reply="Not found in the NIOP documents.")
    _load(store, llm)
    answer = answer_question("SRECON reconciliation posting results", SETTINGS, llm, store)
    assert answer.refused and answer.refusal_reason == "model_not_found"


def test_answer_with_citations(store):
    llm = FakeLLM(reply="SRECON returns posting results [1].")
    _load(store, llm)
    answer = answer_question("SRECON reconciliation posting results", SETTINGS, llm, store)
    assert not answer.refused and answer.refusal_reason is None
    assert answer.citations[0].page == 9
    assert len(answer.retrieved) == 2
    assert answer.latency_ms >= 0


def test_empty_index_raises(store, fake_llm):
    with pytest.raises(EmptyIndex):
        answer_question("What is STRAN?", SETTINGS, fake_llm, store)


def test_blank_question_raises(store, fake_llm):
    with pytest.raises(ValueError):
        answer_question("   ", SETTINGS, fake_llm, store)
