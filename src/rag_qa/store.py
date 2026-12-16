"""Embeddings and the Chroma vector store: adding, deduplicating and updating documents."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rag_qa.chunking import chunk_pages
from rag_qa.config import Config, DocMeta
from rag_qa.ingest import EmptyDocumentError, ExtractionError, load_document, make_doc_id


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

    def count(self) -> int:
        return self.collection.count()

    def ingest(self, path: Path, meta: DocMeta, batch_size: int = 128) -> IngestResult:
        """Read, check, chunk, embed and store one file. Problems are returned, not raised."""
        try:
            pages = load_document(path)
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
                        }
                        for c in batch
                    ],
                )
        except Exception as error:
            self.collection.delete(where={"doc_id": doc_id})   # never leave a half-stored document
            return IngestResult(meta.filename, "failed",
                                detail=f"Storage error ({type(error).__name__})")

        # New chunks are safely stored, so any older version can now go.
        older = {"$and": [{"document": meta.filename}, {"class_id": meta.class_id},
                          {"subject": subject}, {"doc_id": {"$ne": doc_id}}]}
        had_older = bool(self.collection.get(where=older, limit=1)["ids"])
        if had_older:
            self.collection.delete(where=older)
        return IngestResult(meta.filename, "updated" if had_older else "added", len(chunks))
