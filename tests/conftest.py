"""Shared test helpers. Nothing here needs the network, an API key or the embedding model."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from rag_qa.config import Config
from rag_qa.generate import BaseProvider, Usage
from rag_qa.store import VectorStore

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words score higher. Deterministic and instant."""

    dims = 256

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, question: str) -> list[float]:
        return self._vector(question)


class ScriptedProvider(BaseProvider):
    """Returns queued replies (JSON text) or raises queued exceptions, in order."""

    def __init__(self, *replies):
        super().__init__(model="scripted", name="scripted", retry_waits=(0, 0))
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.sleep = lambda seconds: None

    def _call_once(self, system, prompt, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, Usage(True, prompt_tokens=10, output_tokens=5)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path / "data", chroma_dir=tmp_path / "chroma",
                  collection_name="test_materials", chunk_size=200, chunk_overlap=40)


@pytest.fixture
def store(config: Config) -> VectorStore:
    return VectorStore(config, FakeEmbedder(), reset=True)
