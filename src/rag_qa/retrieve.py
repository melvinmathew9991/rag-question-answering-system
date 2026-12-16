"""Semantic search with metadata filters and near-duplicate removal."""
from __future__ import annotations

from dataclasses import dataclass

from rag_qa.store import VectorStore


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk and its similarity to the question."""

    text: str
    document: str
    page: int
    chapter: str
    score: float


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
    result = store.collection.query(
        query_embeddings=[store.embedder.embed_query(question)],
        n_results=k * 2,                     # spare results, in case copies are removed
        where=build_filter(class_id, subject, document),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[Hit] = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                    result["distances"][0], strict=True):
        if not is_near_copy(text, hits):
            hits.append(Hit(text, meta["document"], meta["page"], meta["chapter"], 1 - distance))
    return hits[:k]
