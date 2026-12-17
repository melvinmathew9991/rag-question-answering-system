"""Semantic search with metadata filters and near-duplicate removal.

Exact search (the default since Sprint 3) scores every chunk that passes the filters, so a
question always gets the same results from the same documents. Chroma's approximate HNSW index
(v1) could return a slightly different top 10 after a rebuild (Sprint 2 parity finding, q043).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag_qa.keyword import reciprocal_rank_fusion
from rag_qa.store import VectorStore


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk and its similarity to the question."""

    text: str
    document: str
    page: int
    chapter: str
    score: float                        # cosine similarity to the question
    rerank_score: float | None = None   # set when a reranker has rescored the hit
    fusion_score: float | None = None   # set by hybrid search (reciprocal rank fusion)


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


def chunk_key(meta: dict) -> str:
    """The chunk's stored id, rebuilt from its metadata (see VectorStore.ingest)."""
    return f"{meta['doc_id']}-p{meta['page']}-c{meta['chunk_index']}"


def keyword_candidates(store: VectorStore, question: str, query: list[float],
                       class_id: int | None, subject: str | None, document: str | None,
                       n: int) -> list[tuple[str, dict, float]]:
    """The n best chunks by BM25 among those that pass the filters, with their cosine score.

    Chunks that share no word with the question are left out. Ties keep id order.
    """
    snap = store.snapshot()
    rows = [i for i, meta in enumerate(snap.metadatas)
            if passes_filter(meta, class_id, subject, document)]
    if not rows:
        return []
    bm25 = store.keyword_index().scores(question)[rows]
    best = [b for b in np.argsort(-bm25, kind="stable")[:n] if bm25[b] > 0]
    q = np.asarray(query, dtype=np.float32)
    q = q / (np.linalg.norm(q) or 1.0)
    return [(snap.texts[rows[b]], snap.metadatas[rows[b]], float(snap.vectors[rows[b]] @ q))
            for b in best]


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


def drop_near_copies(candidates: list[tuple[str, dict, float]],
                     fused: dict[str, float] | None = None) -> list[Hit]:
    hits: list[Hit] = []
    for text, meta, score in candidates:
        if not is_near_copy(text, hits):
            hits.append(Hit(text, meta["document"], meta["page"], meta["chapter"], score,
                            fusion_score=fused[chunk_key(meta)] if fused else None))
    return hits


def search(store: VectorStore, question: str, class_id: int | None = None,
           subject: str | None = None, document: str | None = None,
           k: int | None = None) -> tuple[list[Hit], list[Hit]]:
    """Return (vector hits, final hits), each best first; the final list has up to k.

    The vector hits are what the refusal threshold looks at. Without hybrid search the two
    lists are the same hits.
    """
    config = store.config
    k = k or config.top_k
    if store.count() == 0:
        return [], []
    if config.hybrid_search and not config.exact_search:
        raise ValueError("hybrid_search needs exact_search")
    query = store.embedder.embed_query(question)
    find = exact_candidates if config.exact_search else approximate_candidates
    pool = max(k * 2, config.hybrid_pool) if config.hybrid_search else k * 2   # spare results,
    vector = find(store, query, class_id, subject, document, pool)   # in case copies are removed
    vector_hits = drop_near_copies(vector)
    if not config.hybrid_search:
        return vector_hits[:k], vector_hits[:k]

    keyword = keyword_candidates(store, question, query, class_id, subject, document,
                                 config.hybrid_pool)
    by_key = {chunk_key(meta): (text, meta, score) for text, meta, score in keyword + vector}
    fused = dict(reciprocal_rank_fusion([[chunk_key(m) for _, m, _ in vector],
                                         [chunk_key(m) for _, m, _ in keyword]], config.rrf_k))
    hits = drop_near_copies([by_key[key] for key in fused], fused)
    return vector_hits[:k], hits[:k]


def retrieve(store: VectorStore, question: str, class_id: int | None = None,
             subject: str | None = None, document: str | None = None,
             k: int | None = None) -> list[Hit]:
    """Return up to k relevant chunks, best first."""
    return search(store, question, class_id, subject, document, k)[1]
