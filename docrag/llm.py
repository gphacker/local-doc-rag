"""Thin wrapper over the Ollama client so the pipeline depends on a small protocol."""

from __future__ import annotations

from typing import Callable, Protocol, TypeVar

import httpx
import ollama

T = TypeVar("T")


class OllamaUnavailable(RuntimeError):
    """Ollama could not be reached, or the requested model is not available."""


class LLM(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def chat(self, system: str, user: str) -> str: ...

    def health(self) -> bool: ...


def call_ollama(fn: Callable[[], T], url: str) -> T:
    """Run an Ollama call, turning connection and model errors into OllamaUnavailable."""
    try:
        return fn()
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaUnavailable(f"Ollama is not reachable at {url}") from exc
    except ollama.ResponseError as exc:
        raise OllamaUnavailable(f"Ollama error: {exc.error}") from exc


class OllamaClient:
    def __init__(self, url: str, chat_model: str, embed_model: str):
        self._url = url
        self._chat_model = chat_model
        self._embed_model = embed_model
        self._client = ollama.Client(host=url)

    def _call(self, fn: Callable[[], T]) -> T:
        return call_ollama(fn, self._url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._call(lambda: self._client.embed(model=self._embed_model, input=texts))
        return [list(v) for v in response.embeddings]

    def chat(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response = self._call(
            lambda: self._client.chat(
                model=self._chat_model, messages=messages, options={"temperature": 0}
            )
        )
        return response.message.content or ""

    def health(self) -> bool:
        try:
            self._call(self._client.list)
            return True
        except OllamaUnavailable:
            return False
