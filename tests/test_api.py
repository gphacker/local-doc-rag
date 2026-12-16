from fastapi.testclient import TestClient

from conftest import FakeLLM
from docrag.api import create_app
from docrag.config import load_settings
from docrag.engines import ClassicEngine
from docrag.llm import OllamaUnavailable
from docrag.models import Chunk

SETTINGS = load_settings({"RAG_MIN_SCORE": "0.3"})


def _client(store, llm) -> TestClient:
    return TestClient(create_app(SETTINGS, ClassicEngine(SETTINGS, llm, store)))


def _load(store, llm):
    chunk = Chunk("ICD:p9:0", "NIOP_ICD_v2.0", 9, "5.1 SRECON", "SRECON reconciliation file returns posting results")
    store.replace([chunk], llm.embed([chunk.text]))


def test_ask_ok_shape(store):
    llm = FakeLLM(reply="Posting results [1].")
    _load(store, llm)
    body = _client(store, llm).post("/ask", json={"question": "SRECON reconciliation results"}).json()
    assert set(body) == {"answer", "refused", "refusal_reason", "citations", "retrieved", "latency_ms"}
    assert body["citations"][0] == {"n": 1, "doc": "NIOP_ICD_v2.0", "page": 9, "section": "5.1 SRECON"}


def test_ask_422_on_blank_and_too_long(store, fake_llm):
    client = _client(store, fake_llm)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2000}).status_code == 422


def test_ask_409_before_ingest(store, fake_llm):
    response = _client(store, fake_llm).post("/ask", json={"question": "What is STRAN?"})
    assert response.status_code == 409
    assert "run ingest first" in response.json()["detail"]


def test_ask_503_when_ollama_down(store):
    ok = FakeLLM()
    _load(store, ok)
    down = FakeLLM(fail_with=OllamaUnavailable("Ollama is not reachable at http://localhost:11434"))
    response = _client(store, down).post("/ask", json={"question": "SRECON"})
    assert response.status_code == 503
    assert "not reachable" in response.json()["detail"]


def test_ingest_400_without_pdfs(store, fake_llm, tmp_path):
    settings = load_settings({"RAG_DATA_DIR": str(tmp_path / "empty")})
    response = TestClient(create_app(settings, ClassicEngine(settings, fake_llm, store))).post("/ingest")
    assert response.status_code == 400


def test_health(store, fake_llm):
    assert _client(store, fake_llm).get("/health").json() == {"engine": "classic", "ollama": True, "chunks": 0}
