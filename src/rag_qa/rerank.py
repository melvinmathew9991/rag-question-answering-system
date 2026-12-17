"""Reranking: rescore the vector-search candidates with a cross-encoder (Sprint 3).

The embedding model compares a question and a chunk as two separate vectors. A cross-encoder
reads the question and the chunk together, which is slower but more accurate, so it is used
only on the few candidates the vector search returns.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from rag_qa.retrieve import Hit


class Reranker(Protocol):
    """Scores how well each text answers the question; higher is better. Tests use a fake."""

    def score(self, question: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder such as BAAI/bge-reranker-base, loaded on first use."""

    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 16):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict([(question, text) for text in texts],
                                    batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


def rerank(reranker: Reranker, question: str, hits: list[Hit], k: int) -> list[Hit]:
    """Order the hits by the reranker's score and keep k. Ties keep the vector-search order.

    Each hit keeps its vector score in `score` (used for sources and the refusal threshold) and
    gets the reranker's score in `rerank_score`.
    """
    scores = reranker.score(question, [hit.text for hit in hits])
    rescored = [replace(hit, rerank_score=s) for hit, s in zip(hits, scores, strict=True)]
    order = sorted(range(len(rescored)), key=lambda n: -scores[n])   # sorted() is stable
    return [rescored[n] for n in order][:k]
