"""Embeddings and the Chroma vector store: adding, deduplicating and updating documents."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rag_qa.chunking import chunk_pages
from rag_qa.config import Config, DocMeta
from rag_qa.ingest import EmptyDocumentError, ExtractionError, load_document, make_doc_id
from rag_qa.keyword import BM25Index


class Embedder(Protocol):
    """Turns text into normalised vectors. Tests use a small fake."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, question: str) -> list[float]: ...


class BGEEmbedder:
    """BAAI/bge-small-en-v1.5 through sentence-transformers, loaded on first use."""

    def __init__(self, model_name: str, query_instruction: str):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks. BGE needs no instruction for passages."""
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, question: str) -> list[float]:
        """Embed a question with the instruction BGE recommends for search."""
        return self.model.encode(self.query_instruction + question,
                                 normalize_embeddings=True).tolist()


@dataclass(frozen=True)
class Snapshot:
    """Every stored chunk, in id order, with its unit-length vector: the data exact search uses."""

    ids: list[str]
    texts: list[str]
    metadatas: list[dict]
    vectors: np.ndarray   # one row per chunk, float32, normalised


@dataclass(frozen=True)
class IngestResult:
    """What happened to one uploaded file."""

    document: str
    status: str          # added, updated, duplicate, empty or failed
    chunks: int = 0
    detail: str = ""


class VectorStore:
    """A Chroma collection plus the embedder that fills and searches it."""

    def __init__(self, config: Config, embedder: Embedder, client=None, reset: bool = False):
        import chromadb

        self.config = config
        self.embedder = embedder
        self.client = client or chromadb.PersistentClient(path=str(config.chroma_dir))
        names = [c.name for c in self.client.list_collections()]
        if reset and config.collection_name in names:
            self.client.delete_collection(config.collection_name)
        self.collection = self.client.get_or_create_collection(
            config.collection_name, configuration={"hnsw": {"space": "cosine"}}
        )
        self._snapshot: Snapshot | None = None
        self._keyword_index: BM25Index | None = None
        self._neighbours: dict[str, tuple[int | None, int | None]] | None = None

    def count(self) -> int:
        return self.collection.count()

    def _forget_snapshot(self) -> None:
        """Drop everything derived from the stored chunks. Called whenever they change."""
        self._snapshot = self._keyword_index = self._neighbours = None

    def snapshot(self) -> Snapshot:
        """All chunks and vectors, read once and kept until the next change to the store."""
        if self._snapshot is None:
            records = self.collection.get(include=["documents", "metadatas", "embeddings"])
            order = sorted(range(len(records["ids"])), key=lambda n: records["ids"][n])
            vectors = (np.asarray(records["embeddings"], dtype=np.float32)[order] if order
                       else np.zeros((0, 1), dtype=np.float32))
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self._snapshot = Snapshot(
                ids=[records["ids"][n] for n in order],
                texts=[records["documents"][n] for n in order],
                metadatas=[records["metadatas"][n] for n in order],
                vectors=vectors / np.where(norms == 0, 1, norms))
        return self._snapshot

    def neighbour_rows(self) -> dict[str, tuple[int | None, int | None]]:
        """For each chunk id, the snapshot rows of the chunks before and after it in its
        document (ordered by page, then chunk index). Kept with the snapshot."""
        if self._neighbours is None:
            snap = self.snapshot()
            by_doc: dict[str, list[int]] = {}
            for row, meta in enumerate(snap.metadatas):
                by_doc.setdefault(meta["doc_id"], []).append(row)
            self._neighbours = {}
            for rows in by_doc.values():
                rows.sort(key=lambda r: (snap.metadatas[r]["page"],
                                         snap.metadatas[r]["chunk_index"]))
                for n, row in enumerate(rows):
                    self._neighbours[snap.ids[row]] = (rows[n - 1] if n > 0 else None,
                                                       rows[n + 1] if n + 1 < len(rows) else None)
        return self._neighbours

    def documents(self) -> list[dict]:
        """One entry per stored document: its metadata, chunk count and pages.

        Reads the collection directly, so a status check during an upload never caches a
        half-indexed snapshot.
        """
        found: dict[tuple, dict] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            key = (meta["document"], meta["class_id"], meta["subject"])
            entry = found.setdefault(key, {
                "document": meta["document"], "class_id": meta["class_id"],
                "subject": meta["subject"], "chapter": meta["chapter"],
                "chunks": 0, "pages": set()})
            entry["chunks"] += 1
            if meta["page"] > 0:
                entry["pages"].add(meta["page"])
        return [{**entry, "pages": len(entry["pages"])}
                for _, entry in sorted(found.items(), key=lambda item: item[0])]

    def delete_document(self, filename: str, class_id: int, subject: str) -> int:
        """Remove every chunk of one document. Returns how many chunks were removed."""
        where = {"$and": [{"document": filename}, {"class_id": int(class_id)},
                          {"subject": subject.strip().lower()}]}
        removed = len(self.collection.get(where=where, include=[])["ids"])
        if removed:
            self.collection.delete(where=where)
            self._forget_snapshot()
        return removed

    def keyword_index(self) -> BM25Index:
        """A BM25 index over the snapshot's texts, in the same row order."""
        if self._keyword_index is None:
            self._keyword_index = BM25Index(self.snapshot().texts)
        return self._keyword_index

    def ingest(self, path: Path, meta: DocMeta, batch_size: int = 128) -> IngestResult:
        """Read, check, chunk, embed and store one file. Problems are returned, not raised."""
        try:
            pages = load_document(path, self.config.decode_private_use)
        except EmptyDocumentError as error:
            return IngestResult(meta.filename, "empty", detail=str(error))
        except ExtractionError as error:
            return IngestResult(meta.filename, "failed", detail=str(error))

        doc_id = make_doc_id(pages)
        same_text = self.collection.get(where={"doc_id": doc_id}, limit=1, include=["metadatas"])
        if same_text["ids"]:
            stored_as = same_text["metadatas"][0]["document"]
            return IngestResult(meta.filename, "duplicate",
                                detail=f"Same text already stored as {stored_as}")

        chunks = chunk_pages(pages, self.config.chunk_size, self.config.chunk_overlap)
        subject = meta.subject.strip().lower()
        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                self.collection.add(
                    ids=[f"{doc_id}-p{c.page}-c{c.index}" for c in batch],
                    embeddings=self.embedder.embed_passages([c.text for c in batch]),
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "doc_id": doc_id,
                            "document": meta.filename,
                            "class_id": meta.class_id,
                            "subject": subject,
                            "chapter": meta.chapter,
                            "page": c.page,
                            "chunk_index": c.index,
                            "section": c.section,
                        }
                        for c in batch
                    ],
                )
        except Exception as error:
            self.collection.delete(where={"doc_id": doc_id})   # never leave a half-stored document
            self._forget_snapshot()
            return IngestResult(meta.filename, "failed",
                                detail=f"Storage error ({type(error).__name__})")

        # New chunks are safely stored, so any older version can now go.
        older = {"$and": [{"document": meta.filename}, {"class_id": meta.class_id},
                          {"subject": subject}, {"doc_id": {"$ne": doc_id}}]}
        had_older = bool(self.collection.get(where=older, limit=1)["ids"])
        if had_older:
            self.collection.delete(where=older)
        self._forget_snapshot()
        return IngestResult(meta.filename, "updated" if had_older else "added", len(chunks))
