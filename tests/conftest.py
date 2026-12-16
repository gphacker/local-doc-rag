import hashlib
import math
import re

import pytest

from niop_rag.store import VectorStore

DIM = 64


def _bow_vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeLLM:
    """Deterministic stand-in for Ollama: bag-of-words embeddings and a scripted chat reply."""

    def __init__(self, reply: str = "", fail_with: Exception | None = None):
        self.reply = reply
        self.fail_with = fail_with
        self.chat_calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail_with:
            raise self.fail_with
        return [_bow_vector(t) for t in texts]

    def chat(self, system: str, user: str) -> str:
        if self.fail_with:
            raise self.fail_with
        self.chat_calls += 1
        return self.reply

    def health(self) -> bool:
        return self.fail_with is None


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", "test")
