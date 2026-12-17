"""Hybrid search: BM25 keyword ranking merged with vector ranking by reciprocal rank fusion."""
import dataclasses

import pytest

from rag_qa.config import DocMeta
from rag_qa.keyword import BM25Index, reciprocal_rank_fusion, tokenize
from rag_qa.retrieve import chunk_key, keyword_candidates, search

PHYSICS = DocMeta("fluids.txt", 11, "physics", "Fluids")
SCIENCE = DocMeta("pressure_8.txt", 8, "science", "Pressure")
TEXT = "\n\n".join([
    "Pressure in a liquid increases with depth below the surface.",
    "Bernoulli's principle relates the pressure and speed of a moving fluid.",
    "Viscosity is the internal friction between layers of a fluid.",
    "Surface tension makes a liquid surface behave like a stretched membrane.",
])


def add(store, tmp_path, meta, text):
    folder = tmp_path / meta.class_id.__str__()
    folder.mkdir(exist_ok=True)
    (folder / meta.filename).write_text(text, encoding="utf-8")
    return store.ingest(folder / meta.filename, meta)


def hybrid(store, **changes):
    store.config = dataclasses.replace(store.config, hybrid_search=True, chunk_size=80,
                                       chunk_overlap=0, **changes)
    return store


def test_tokenize_drops_stopwords_and_plural_s():
    assert tokenize("What is the Pressure of liquids? Gauss's law, 2 forces") == [
        "pressure", "liquid", "gauss", "law", "2", "force"]
    assert tokenize("Bernoulli\u2019s principle") == ["bernoulli", "principle"]
    assert tokenize("glass mass") == ["glass", "mass"]


def test_bm25_ranks_rare_matching_words_first():
    index = BM25Index(["the pressure of a fluid", "viscosity of a fluid", "pressure and depth"])
    scores = index.scores("viscosity")
    assert scores.argmax() == 1 and scores[0] == scores[2] == 0
    both = index.scores("pressure depth")
    assert both[2] > both[0] > both[1] == 0
    assert BM25Index([]).scores("anything").size == 0


def test_reciprocal_rank_fusion():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)
    assert [key for key, _ in reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]])] == [
        "a", "c", "b"]
    assert [key for key, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == ["x", "y"]


def test_keyword_candidates_respect_filters_and_give_cosine(store, tmp_path):
    hybrid(store)
    add(store, tmp_path, PHYSICS, TEXT)
    add(store, tmp_path, SCIENCE, "Viscosity also matters for winds and storms.")
    query = store.embedder.embed_query("viscosity")
    found = keyword_candidates(store, "viscosity", query, 11, "physics", None, 5)
    assert [meta["document"] for _, meta, _ in found] == ["fluids.txt"]
    assert "Viscosity" in found[0][0] and -1.0 <= found[0][2] <= 1.0
    assert keyword_candidates(store, "unrelated words", query, 11, "physics", None, 5) == []


def test_hybrid_merges_both_rankings_and_keeps_cosine(store, tmp_path):
    hybrid(store)
    add(store, tmp_path, PHYSICS, TEXT)
    vector, hits = search(store, "Why does a fluid have viscosity?", 11, "physics", k=3)
    assert len(hits) == 3 and all(h.fusion_score is not None for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.fusion_score)
    assert "Viscosity" in hits[0].text
    assert all(h.fusion_score is None for h in vector)   # the vector list is unchanged
    assert vector == sorted(vector, key=lambda h: -h.score)


def test_hybrid_leaves_the_vector_hits_for_the_threshold(store, tmp_path):
    add(store, tmp_path, PHYSICS, TEXT)
    store.config = dataclasses.replace(store.config, chunk_size=80, chunk_overlap=0)
    plain_vector, plain_hits = search(store, "surface membrane", 11, "physics", k=3)
    hybrid_vector, _ = search(hybrid(store), "surface membrane", 11, "physics", k=3)
    assert [(h.text, h.score) for h in hybrid_vector] == [(h.text, h.score) for h in plain_vector]
    assert plain_vector == plain_hits


def test_keyword_index_follows_changes(store, tmp_path):
    hybrid(store)
    add(store, tmp_path, PHYSICS, "Version one is about buoyancy.")
    assert "buoyancy" in search(store, "buoyancy", k=1)[1][0].text
    add(store, tmp_path, PHYSICS, "Version two is about capillary rise.")   # replaces it
    texts = [h.text for h in search(store, "capillary buoyancy", k=5)[1]]
    assert texts == ["Version two is about capillary rise."]


def test_chunk_key_matches_stored_ids(store, tmp_path):
    add(store, tmp_path, PHYSICS, TEXT)
    snap = store.snapshot()
    assert [chunk_key(meta) for meta in snap.metadatas] == snap.ids


def test_hybrid_needs_exact_search(store, tmp_path):
    add(store, tmp_path, PHYSICS, TEXT)
    hybrid(store, exact_search=False)
    with pytest.raises(ValueError, match="exact_search"):
        search(store, "pressure", k=3)
