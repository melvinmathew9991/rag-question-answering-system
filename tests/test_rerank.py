"""Reranking: a cross-encoder reorders the vector candidates; the refusal gate is unchanged."""
import dataclasses
import json

from rag_qa.config import DocMeta
from rag_qa.pipeline import RAGPipeline
from rag_qa.rerank import CrossEncoderReranker, rerank
from rag_qa.retrieve import Hit

from .conftest import ScriptedProvider

HITS = [Hit(f"chunk {n}", "fluids.pdf", n, "Fluids", 0.9 - n / 100) for n in range(6)]
NOTES = DocMeta("fluids.txt", 11, "physics", "Fluids")
TEXT = "\n\n".join([
    "Pressure in a liquid increases with depth below the surface.",
    "Buoyancy is the upward force a liquid exerts on a body.",
    "Bernoulli's principle relates the pressure and speed of a moving fluid.",
    "Viscosity is the internal friction between layers of a fluid.",
    "Surface tension makes a liquid surface behave like a stretched membrane.",
])


class KeywordReranker:
    """Scores a text by whether it contains a keyword; records what it was asked."""

    def __init__(self, keyword: str):
        self.keyword = keyword
        self.seen: list[list[str]] = []

    def score(self, question, texts):
        self.seen.append(list(texts))
        return [1.0 if self.keyword in text.lower() else 0.0 for text in texts]


def test_rerank_orders_by_reranker_score_and_keeps_vector_score():
    reranker = KeywordReranker("chunk 4")
    hits = rerank(reranker, "q", HITS, k=3)
    assert [h.page for h in hits] == [4, 0, 1]   # ties keep the vector order
    assert hits[0].score == HITS[4].score and hits[0].rerank_score == 1.0
    assert [h.rerank_score for h in hits[1:]] == [0.0, 0.0]


def test_rerank_of_nothing_is_nothing():
    assert rerank(KeywordReranker("x"), "q", [], k=5) == []
    assert CrossEncoderReranker("not-loaded").score("q", []) == []   # no model load needed


def build(config, store, tmp_path, reranker, *replies, **changes):
    config = dataclasses.replace(config, **changes)
    store.config = config
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / NOTES.filename).write_text(TEXT, encoding="utf-8")
    pipeline = RAGPipeline(config, store=store, provider=ScriptedProvider(*replies),
                           reranker=reranker)
    pipeline.ingest(folder / NOTES.filename, NOTES)
    return pipeline


def test_search_without_reranker_returns_one_list(config, store, tmp_path):
    pipeline = build(config, store, tmp_path, None, chunk_size=80, chunk_overlap=0)
    candidates, hits = pipeline.search("liquid pressure depth", 11, "physics", k=3)
    assert candidates == hits and len(hits) == 3


def test_reranker_sees_all_candidates_and_top_k_are_kept(config, store, tmp_path):
    reranker = KeywordReranker("viscosity")
    pipeline = build(config, store, tmp_path, reranker, chunk_size=80, chunk_overlap=0,
                     top_k=2, rerank_candidates=4)
    candidates, hits = pipeline.search("liquid pressure depth", 11, "physics")
    assert len(reranker.seen[0]) == len(candidates) == 4 and len(hits) == 2
    if any("Viscosity" in c.text for c in candidates):
        assert "Viscosity" in hits[0].text
    assert pipeline.retrieve("liquid pressure depth", 11, "physics") == hits


def test_refusal_gate_uses_the_best_vector_score(config, store, tmp_path):
    """The reranker may move the best vector hit down; the gate still sees its score."""
    reply = json.dumps({"answerable": True, "answer": "Viscosity is friction.",
                        "used_context": [1]})
    reranker = KeywordReranker("viscosity")
    pipeline = build(config, store, tmp_path, reranker, reply, chunk_size=80, chunk_overlap=0,
                     top_k=2, rerank_candidates=5)
    question = "Why does pressure in a liquid increase with depth?"
    candidates, hits = pipeline.search(question, 11, "physics")
    threshold = (hits[0].score + candidates[0].score) / 2
    assert hits[0].score < candidates[0].score   # reranking moved the best vector hit down
    pipeline.config = dataclasses.replace(pipeline.config, score_threshold=threshold)
    response = pipeline.ask_question(question, 11, "physics")
    assert response["status"] == "success"
    assert "Viscosity" in pipeline.provider.prompts[0].split("[1]")[1].split("[2]")[0]
