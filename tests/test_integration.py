"""End-to-end against a real local Ollama and the downloaded PDFs. Run: pytest -m slow"""

from pathlib import Path

import pytest

from docrag.config import load_settings
from docrag.ingest import ingest
from docrag.llm import OllamaClient
from docrag.pipeline import answer_question
from docrag.store import VectorStore

pytestmark = pytest.mark.slow


def test_end_to_end(tmp_path):
    settings = load_settings({})
    pdfs = sorted(Path("data").glob("*.pdf"))
    if not pdfs:
        pytest.skip("run scripts/download_niop_docs.sh first")
    llm = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    store = VectorStore(tmp_path / "chroma", "e2e")
    assert ingest(pdfs, settings, llm, store).chunks > 100
    answer = answer_question("What does the SRECON file reconcile?", settings, llm, store)
    assert not answer.refused, answer
    assert answer.citations
