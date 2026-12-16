"""End-to-end against a real local Ollama and the downloaded PDFs. Run: pytest -m slow"""

from pathlib import Path

import pytest

from niop_rag.config import load_settings
from niop_rag.ingest import ingest
from niop_rag.llm import OllamaClient
from niop_rag.pipeline import answer_question
from niop_rag.store import VectorStore

pytestmark = pytest.mark.slow


def test_end_to_end(tmp_path):
    settings = load_settings({})
    pdfs = sorted(Path("data").glob("*.pdf"))
    if not pdfs:
        pytest.skip("run scripts/download_docs.sh first")
    llm = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    store = VectorStore(tmp_path / "chroma", "e2e")
    assert ingest(pdfs, settings, llm, store) > 100
    answer = answer_question("What does the SRECON file reconcile?", settings, llm, store)
    assert not answer.refused, answer
    assert answer.citations
