"""Semantic search with metadata filters and near-duplicate removal.

Exact search (the default since Sprint 3) scores every chunk that passes the filters, so a
question always gets the same results from the same documents. Chroma's approximate HNSW index
(v1) could return a slightly different top 10 after a rebuild (Sprint 2 parity finding, q043).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag_qa.store import VectorStore


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk and its similarity to the question."""

    text: str
    document: str
    page: int
    chapter: str
    score: float                        # cosine similarity from the vector search
    rerank_score: float | None = None   # set when a reranker has rescored the hit


def build_filter(class_id: int | None, subject: str | None, document: str | None) -> dict | None:
    """Turn the given values into a Chroma filter."""
    conditions: list[dict] = []
    if class_id is not None:
        conditions.append({"class_id": int(class_id)})
    if subject:
        conditions.append({"subject": subject.strip().lower()})
    if document:
        conditions.append({"document": document})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def passes_filter(meta: dict, class_id: int | None, subject: str | None,
                  document: str | None) -> bool:
    """The same test as build_filter, applied to one chunk's metadata."""
    return ((class_id is None or meta["class_id"] == int(class_id))
            and (not subject or meta["subject"] == subject.strip().lower())
            and (not document or meta["document"] == document))


def exact_candidates(store: VectorStore, query: list[float], class_id: int | None,
                     subject: str | None, document: str | None,
                     n: int) -> list[tuple[str, dict, float]]:
    """The n best chunks by cosine similarity over every chunk that passes the filters.

    Ties keep id order, so the result is fully deterministic.
    """
    snap = store.snapshot()
    rows = [i for i, meta in enumerate(snap.metadatas)
            if passes_filter(meta, class_id, subject, document)]
    if not rows:
        return []
    q = np.asarray(query, dtype=np.float32)
    q = q / (np.linalg.norm(q) or 1.0)
    scores = snap.vectors[rows] @ q
    best = np.argsort(-scores, kind="stable")[:n]
    return [(snap.texts[rows[b]], snap.metadatas[rows[b]], float(scores[b])) for b in best]


def approximate_candidates(store: VectorStore, query: list[float], class_id: int | None,
                           subject: str | None, document: str | None,
                           n: int) -> list[tuple[str, dict, float]]:
    """The v1 search: Chroma's HNSW index, scores as 1 - cosine distance."""
    result = store.collection.query(
        query_embeddings=[query], n_results=n,
        where=build_filter(class_id, subject, document),
        include=["documents", "metadatas", "distances"],
    )
    return [(text, meta, 1 - distance) for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True)]


def is_near_copy(text: str, kept: list[Hit], limit: float = 0.9) -> bool:
    """True if almost all words match a chunk that was already kept."""
    words = set(text.lower().split())
    for hit in kept:
        other = set(hit.text.lower().split())
        if len(words & other) / max(len(words | other), 1) >= limit:
            return True
    return False


def retrieve(store: VectorStore, question: str, class_id: int | None = None,
             subject: str | None = None, document: str | None = None,
             k: int | None = None) -> list[Hit]:
    """Return up to k relevant chunks, best first."""
    k = k or store.config.top_k
    if store.count() == 0:
        return []
    search = exact_candidates if store.config.exact_search else approximate_candidates
    candidates = search(store, store.embedder.embed_query(question), class_id, subject, document,
                        k * 2)                # spare results, in case copies are removed
    hits: list[Hit] = []
    for text, meta, score in candidates:
        if not is_near_copy(text, hits):
            hits.append(Hit(text, meta["document"], meta["page"], meta["chapter"], score))
    return hits[:k]
