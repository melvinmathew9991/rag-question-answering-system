"""HTTP API for the question answering pipeline (Sprint 5, proof of concept).

Run from the project root:   uvicorn rag_qa.api:app --port 8000
Interactive docs:            http://localhost:8000/docs

The pipeline is built once at start-up. On the first start the seven dataset files in data/
are indexed into chroma_db/ (about 2-3 minutes); later starts reuse the stored index.
Chroma runs embedded in this process; no Chroma server is started (see planning/SPRINTS.md).
"""
from __future__ import annotations

import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_qa import __version__
from rag_qa.config import DocMeta, config_from_env
from rag_qa.ingest import READERS
from rag_qa.pipeline import RAGPipeline

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_DIR = Path("data/uploads")

_pipeline: RAGPipeline | None = None
_lock = threading.Lock()   # the pipeline and its index are not safe for concurrent use


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000,
                          examples=["What is the law of conservation of momentum?"])
    class_id: int = Field(ge=1, le=12, examples=[11])
    subject: str = Field(min_length=1, max_length=50, examples=["physics"])


class Source(BaseModel):
    document: str
    page: int | None
    relevance_score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    status: Literal["success", "out_of_scope", "error"]
    answered_by: str | None = Field(
        description="provider:model that wrote the answer; null when no model answered")


class Document(BaseModel):
    document: str
    class_id: int
    subject: str
    chapter: str
    chunks: int
    pages: int


class IngestResponse(BaseModel):
    document: str
    status: str
    chunks: int
    detail: str


def build_pipeline() -> RAGPipeline:
    """The pipeline from .env settings, with the dataset indexed if the store is empty."""
    load_dotenv(".env")
    pipeline = RAGPipeline(config_from_env())
    if pipeline.store.count() == 0:
        pipeline.ingest_dataset()
    return pipeline


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = build_pipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not app.dependency_overrides:   # tests supply their own pipeline
        get_pipeline()
    yield


app = FastAPI(title="RAG study tutor", version=__version__, lifespan=lifespan,
              description="Answers students' questions from their class's study materials, "
                          "with page citations, and refuses when the materials do not cover "
                          "the question.")


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    config = pipeline.config
    return {"status": "ok", "chunks": pipeline.store.count(),
            "documents": len(pipeline.store.documents()),
            "llm": f"{config.llm_provider}:{config.llm_model}",
            "fallback": (f"{config.fallback_provider}:{config.fallback_model}"
                         if config.fallback_provider else None)}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    with _lock:
        response = pipeline.ask_question(request.question, request.class_id, request.subject)
        return {**response, "answered_by": pipeline.answered_by}


@app.get("/documents", response_model=list[Document])
def documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[dict]:
    with _lock:
        return pipeline.store.documents()


def safe_filename(name: str) -> str:
    """Keep only the base name, with letters, digits, dot, dash and underscore."""
    base = Path(name or "").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned or Path(cleaned).suffix.lower() not in READERS:
        raise HTTPException(415, f"Upload a {', '.join(sorted(READERS))} file")
    return cleaned


@app.post("/documents", response_model=IngestResponse)
def upload_document(file: UploadFile = File(...), class_id: int = Form(..., ge=1, le=12),
                    subject: str = Form(..., min_length=1, max_length=50),
                    chapter: str = Form(..., min_length=1, max_length=200),
                    pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    filename = safe_filename(file.filename or "")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB")
    folder = pipeline.config.data_dir / UPLOAD_DIR.name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_bytes(data)
    with _lock:
        result = pipeline.ingest(path, DocMeta(filename, class_id, subject, chapter))
    if result.status in ("empty", "failed"):
        raise HTTPException(422, f"{result.document}: {result.detail}")
    return {"document": result.document, "status": result.status, "chunks": result.chunks,
            "detail": result.detail}


@app.delete("/documents/{filename}")
def delete_document(filename: str, class_id: int, subject: str,
                    pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    with _lock:
        removed = pipeline.store.delete_document(filename, class_id, subject)
    if not removed:
        raise HTTPException(404, "No such document for this class and subject")
    return {"document": filename, "chunks_removed": removed}
