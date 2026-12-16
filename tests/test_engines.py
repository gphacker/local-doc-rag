"""Engine selection: RAG_ENGINE / --engine picks the hand-built or the LangChain pipeline."""

from conftest import FakeLLM
from docrag.cli import _parser, _settings_for
from docrag.config import load_settings
from docrag.engines import ClassicEngine, build_engine
from docrag.lc_pipeline import LangChainEngine
from docrag.models import Chunk


def test_build_engine_classic_by_default():
    assert isinstance(build_engine(load_settings({})), ClassicEngine)


def test_build_engine_langchain():
    assert isinstance(build_engine(load_settings({"RAG_ENGINE": "langchain"})), LangChainEngine)


def test_classic_engine_answers_through_existing_pipeline(store):
    llm = FakeLLM(reply="Posting results [1].")
    chunk = Chunk("ICD:p9:0", "NIOP_ICD_v2.0", 9, None, "SRECON reconciliation file returns posting results")
    store.replace([chunk], llm.embed([chunk.text]))
    engine = ClassicEngine(load_settings({"RAG_MIN_SCORE": "0.3"}), llm, store)

    answer = engine.ask("SRECON reconciliation results")

    assert engine.count() == 1
    assert [(c.doc, c.page) for c in answer.citations] == [("NIOP_ICD_v2.0", 9)]


def test_cli_engine_flag_overrides_environment():
    args = _parser().parse_args(["--engine", "langchain", "ask", "What is STRAN?"])

    assert _settings_for(args, {"RAG_ENGINE": "classic"}).engine == "langchain"


def test_cli_without_flag_uses_environment():
    args = _parser().parse_args(["ask", "What is STRAN?"])

    assert _settings_for(args, {"RAG_ENGINE": "langchain"}).engine == "langchain"
