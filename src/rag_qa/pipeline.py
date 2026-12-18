"""The question answering pipeline: retrieve, check scope, generate, cite."""
from __future__ import annotations

from pathlib import Path

from rag_qa.config import DATASET, Config, DocMeta
from rag_qa.generate import (
    BaseProvider,
    FallbackProvider,
    LLMServiceError,
    build_prompt,
    generate_answer,
    make_answer_provider,
)
from rag_qa.rerank import CrossEncoderReranker, Reranker, rerank
from rag_qa.retrieve import Hit, add_neighbours, search
from rag_qa.store import BGEEmbedder, Embedder, IngestResult, VectorStore


class OutOfScopeError(Exception):
    """The study materials do not contain enough information to answer."""


OUT_OF_SCOPE_MESSAGE = ("I could not find enough information in the study materials "
                        "to answer this question.")
UNAVAILABLE_MESSAGE = "The answer service is unavailable. Please try again."


def collect_sources(hits: list[Hit], used: list[int]) -> list[dict]:
    """Turn cited context numbers into sources, one per document page, using stored metadata."""
    best: dict[tuple[str, int], float] = {}
    for number in used:
        if 1 <= number <= len(hits):
            hit = hits[number - 1]
            key = (hit.document, hit.page)
            best[key] = max(best.get(key, 0.0), hit.score)
    return [
        {"document": document, "page": page if page > 0 else None,
         "relevance_score": round(score, 2)}
        for (document, page), score in sorted(best.items(), key=lambda item: -item[1])
    ]


class RAGPipeline:
    """Holds the vector store and the LLM provider, and answers questions.

    `answered_by` names the model ("provider:model") that produced the last answer, or None
    when no model answered. With a fallback configured, it shows which answers came from the
    local model; the response dict itself keeps the v1 structure.
    """

    def __init__(self, config: Config, store: VectorStore | None = None,
                 provider: BaseProvider | FallbackProvider | None = None,
                 embedder: Embedder | None = None,
                 reranker: Reranker | None = None,
                 reset: bool = False):
        self.config = config
        if store is None:
            embedder = embedder or BGEEmbedder(config.embedding_model, config.query_instruction)
            store = VectorStore(config, embedder, reset=reset)
        self.store: VectorStore = store
        self.provider = provider or make_answer_provider(config)
        if reranker is None and config.reranker_model:
            reranker = CrossEncoderReranker(config.reranker_model,
                                            max_length=config.rerank_max_length)
        self.reranker = reranker
        self.answered_by: str | None = None

    def ingest(self, path: Path, meta: DocMeta) -> IngestResult:
        return self.store.ingest(path, meta)

    def ingest_dataset(self, include_held_back: bool = True) -> list[IngestResult]:
        """Index the project dataset from config.data_dir. Held-back files go last, as in v1."""
        metas = [m for m in DATASET if not m.held_back]
        metas += [m for m in DATASET if m.held_back and include_held_back]
        return [self.ingest(self.config.data_dir / meta.filename, meta) for meta in metas]

    def search(self, question: str, class_id: int | None = None, subject: str | None = None,
               document: str | None = None,
               k: int | None = None) -> tuple[list[Hit], list[Hit]]:
        """Return (vector hits, final hits). The threshold uses the best vector hit."""
        k = k or self.config.top_k
        if self.reranker is None:
            return search(self.store, question, class_id, subject, document, k)
        vector, candidates = search(self.store, question, class_id, subject, document,
                                    max(k, self.config.rerank_candidates))
        return vector, rerank(self.reranker, question, candidates, k)

    def retrieve(self, question: str, class_id: int | None = None, subject: str | None = None,
                 document: str | None = None, k: int | None = None) -> list[Hit]:
        """The k chunks given to the LLM, best first."""
        return self.search(question, class_id, subject, document, k)[1]

    def context(self, question: str, class_id: int | None = None, subject: str | None = None,
                document: str | None = None) -> tuple[list[Hit], list[Hit]]:
        """Return (vector hits, the context given to the LLM): the final hits, with their
        neighbouring chunks when neighbour_hits is set."""
        vector, hits = self.search(question, class_id, subject, document)
        if self.config.neighbour_hits:
            if not self.config.exact_search:
                raise ValueError("neighbour_hits needs exact_search")
            hits = add_neighbours(self.store, hits, question, self.config.neighbour_hits,
                                  self.config.neighbour_chars)
        return vector, hits

    def answer_from_materials(self, question: str, class_id: int,
                              subject: str) -> tuple[str, list[dict]]:
        """Return an answer and its sources, or raise OutOfScopeError."""
        candidates, hits = self.context(question, class_id=class_id, subject=subject)
        if not hits:
            raise OutOfScopeError("No study material for this class and subject")
        threshold = self.config.score_threshold
        # The best cosine score, whatever the reranker's order or the section penalty.
        best = max(hit.score for hit in candidates)
        if best < threshold:
            raise OutOfScopeError(f"Best score {best:.2f} is below {threshold}")

        first_call = len(self.provider.calls)
        reply = generate_answer(self.provider, build_prompt(question, hits, class_id, subject))
        self.answered_by = next((c.label for c in reversed(self.provider.calls[first_call:])
                                 if c.ok), None)
        if not reply.answerable or not reply.answer.strip():
            raise OutOfScopeError("The retrieved text does not contain the answer")
        sources = collect_sources(hits, reply.used_context)
        if not sources:
            raise OutOfScopeError("The answer did not cite any retrieved text")
        return reply.answer.strip(), sources

    def ask_question(self, question, class_id, subject) -> dict:
        """Answer a student's question from the study materials for one class and subject."""
        result = {"question": question, "answer": "", "sources": [], "status": "error"}
        self.answered_by = None
        if not isinstance(question, str) or not question.strip():
            return {**result, "answer": "Please enter a question."}
        try:
            class_id, subject = int(class_id), subject.strip()
        except (TypeError, ValueError, AttributeError):
            subject = ""
        if not subject:
            return {**result, "answer": "Please give a valid class and subject."}

        try:
            answer, sources = self.answer_from_materials(question.strip(), class_id, subject)
            return {**result, "answer": answer, "sources": sources, "status": "success"}
        except OutOfScopeError:
            return {**result, "answer": OUT_OF_SCOPE_MESSAGE, "status": "out_of_scope"}
        except LLMServiceError:
            return {**result, "answer": UNAVAILABLE_MESSAGE}
