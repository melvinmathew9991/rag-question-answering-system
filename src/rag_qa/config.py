"""Settings for the whole pipeline, and the documents that make up the dataset."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings used by the whole pipeline. Defaults match the v1 notebook."""

    data_dir: Path = Path("data")
    chroma_dir: Path = Path("chroma_db")
    collection_name: str = "study_materials"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    # Shift private-use copies of ASCII (U+F020-F07E) back to text when reading (Sprint 3,
    # brought forward from Sprint 4). False reads text as the v1 notebook did.
    decode_private_use: bool = True
    chunk_size: int = 1000     # characters
    chunk_overlap: int = 150   # characters
    top_k: int = 5
    # True: exact cosine search over every chunk that passes the filters (Sprint 3), so results
    # never vary between index rebuilds. False: Chroma's approximate HNSW index, as in v1.
    exact_search: bool = True
    # Reranking (Sprint 3): a cross-encoder rescores the best rerank_candidates vector hits and
    # top_k are kept. Empty = off. The refusal threshold still uses the best vector score.
    reranker_model: str = ""
    rerank_candidates: int = 20
    rerank_max_length: int = 512   # tokens of question + chunk the reranker reads
    # Hybrid search (Sprint 3): BM25 keyword ranking merged with the vector ranking by
    # reciprocal rank fusion. Needs exact_search. The threshold still uses the best vector score.
    hybrid_search: bool = False
    hybrid_pool: int = 20   # chunks taken from each ranking before fusion
    rrf_k: int = 60         # the usual constant in 1 / (rrf_k + rank)
    # Neighbouring chunks (Sprint 3): the top neighbour_hits hits also bring the end of the
    # chunk before and the start of the chunk after (in document order, across page breaks),
    # each cut to neighbour_chars characters. 0 = off. Needs exact_search.
    neighbour_hits: int = 0
    neighbour_chars: int = 400
    # End-of-chapter sections (Sprint 3): chunks are labelled body, summary, points_to_ponder or
    # exercises when indexed. Chunks in demoted_sections rank as if their cosine score were
    # section_penalty lower; the score itself, which the threshold and sources use, is
    # unchanged. 0 = off. Needs exact_search.
    section_penalty: float = 0.0
    demoted_sections: tuple[str, ...] = ("exercises",)
    # Refusal threshold on the best cosine score. v1 used 0.66 (notebook section 3.1). Sprint 3
    # recalibrated it on dev: 0.60 passes every answerable question; the near misses it lets
    # through are refused by the model's own answerable check (dev_gemini_threshold_0.60).
    score_threshold: float = 0.60
    # Answering model. provider is "gemini" (default) or "ollama" (local).
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    ollama_host: str = "http://localhost:11434"
    retry_waits: tuple[int, ...] = (10, 30)   # seconds to wait before each retry
    # Emergency fallback: used only when the answering model is unavailable after its retries.
    # Off by default. "ollama" turns it on with fallback_model (llama3.1:8b by default).
    fallback_provider: str | None = None
    fallback_model: str = ""
    fallback_cooldown: float = 300.0   # seconds to go straight to the fallback after a failure

    def with_overrides(self, **changes) -> Config:
        """Return a copy with some settings changed, ignoring values that are None."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "ollama": "llama3.1:8b"}


def config_from_env(**overrides) -> Config:
    """Build a Config from RAG_QA_* environment variables, then apply overrides."""
    provider = overrides.pop("llm_provider", None) or os.getenv("RAG_QA_PROVIDER") or "gemini"
    model = overrides.pop("llm_model", None) or os.getenv("RAG_QA_MODEL") or DEFAULT_MODELS.get(provider, "")
    host = overrides.pop("ollama_host", None) or os.getenv("OLLAMA_HOST") or Config.ollama_host
    # An explicit fallback_provider="" turns the fallback off whatever the environment says.
    fallback = overrides.pop("fallback_provider", None)
    if fallback is None:
        fallback = os.getenv("RAG_QA_FALLBACK", "")
    fallback = fallback.strip().lower()
    fallback = None if fallback in ("", "none", "off") else fallback
    fallback_model = (overrides.pop("fallback_model", None) or os.getenv("RAG_QA_FALLBACK_MODEL")
                      or DEFAULT_MODELS.get(fallback or "", ""))
    return Config(llm_provider=provider, llm_model=model, ollama_host=host,
                  fallback_provider=fallback, fallback_model=fallback_model
                  ).with_overrides(**overrides)


def get_api_key() -> str:
    """Return the Gemini API key, or raise a clear error if it is missing."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_key_here":
        raise RuntimeError("GEMINI_API_KEY not found. Add it to the .env file in the project root.")
    return key


@dataclass(frozen=True)
class DocMeta:
    """Details a person supplies when uploading a document."""

    filename: str
    class_id: int
    subject: str
    chapter: str
    held_back: bool = False   # True = added later, in the notebook's new-upload test


DATASET = [
    DocMeta("physics_11_ch04_laws_of_motion.pdf", 11, "physics", "Laws of Motion"),
    DocMeta("physics_11_ch05_work_energy_power.pdf", 11, "physics", "Work, Energy and Power"),
    DocMeta("physics_11_ch07_gravitation.pdf", 11, "physics", "Gravitation"),
    DocMeta("physics_11_ch09_fluids.pdf", 11, "physics", "Mechanical Properties of Fluids"),
    DocMeta("physics_11_ch10_thermal.pdf", 11, "physics", "Thermal Properties of Matter",
            held_back=True),
    DocMeta("science_08_pressure.pdf", 8, "science", "Pressure, Winds, Storms, and Cyclones"),
    DocMeta("physics_11_notes.docx", 11, "physics", "Revision notes"),
]
