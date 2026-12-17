"""Neighbouring chunks: the chunk before and after a hit, in document order across pages."""
import dataclasses
import json

import pytest

from rag_qa.pipeline import RAGPipeline
from rag_qa.retrieve import add_neighbours, cut_text, search

from .conftest import ScriptedProvider

# One document, two pages: page 3 has chunks 0-1, page 4 has chunks 0-1 (indexes restart).
CHUNKS = [
    (3, 0, "Gravity pulls every object towards the Earth."),
    (3, 1, "Newton stated a law that applies to every pair of bodies in the universe."),
    (4, 0, "The force is proportional to the product of the two masses."),
    (4, 1, "Weight is the force of gravity on a body."),
]


def store_document(store, chunks=CHUNKS, doc_id="docA", filename="gravitation.pdf"):
    store._snapshot = store._keyword_index = store._neighbours = None
    store.collection.add(
        ids=[f"{doc_id}-p{page}-c{index}" for page, index, _ in chunks],
        embeddings=store.embedder.embed_passages([text for *_, text in chunks]),
        documents=[text for *_, text in chunks],
        metadatas=[{"doc_id": doc_id, "document": filename, "class_id": 11,
                    "subject": "physics", "chapter": "Gravitation", "page": page,
                    "chunk_index": index} for page, index, _ in chunks])


def hit_for(store, text):
    return next(h for h in search(store, text, k=4)[1] if h.text == text)


def test_cut_text():
    text = "one two three four five six seven eight nine ten"
    assert cut_text(text, 100, keep_end=True) == text
    assert cut_text(text, 20, keep_end=False) == "one two three four..."
    assert cut_text(text, 20, keep_end=True) == "...seven eight nine ten"   # cut between words
    assert cut_text(text, 22, keep_end=True) == "...seven eight nine ten"   # cut inside a word
    assert cut_text(text, 18, keep_end=False) == "one two three four..."


def test_neighbours_follow_document_order_across_pages(store):
    store_document(store)
    store_document(store, [(1, 0, "Another file entirely.")], doc_id="docB", filename="b.pdf")
    rows = store.neighbour_rows()
    snap = store.snapshot()
    before, after = rows["docA-p3-c1"]
    assert snap.ids[before] == "docA-p3-c0" and snap.ids[after] == "docA-p4-c0"
    assert rows["docA-p3-c0"][0] is None and rows["docA-p4-c1"][1] is None
    assert rows["docB-p1-c0"] == (None, None)


def test_add_neighbours_in_reading_order_with_own_pages(store):
    store_document(store)
    hit = hit_for(store, CHUNKS[1][2])
    out = add_neighbours(store, [hit], "Newton's law", n_hits=1, chars=400)
    assert [(h.page, h.neighbour) for h in out] == [(3, True), (3, False), (4, True)]
    assert out[2].text == CHUNKS[2][2]   # the idea continues on the next page
    assert all(-1.0001 <= h.score <= 1.0001 for h in out)   # cosine, float32


def test_add_neighbours_skips_present_chunks_and_respects_limits(store):
    store_document(store)
    first, second = hit_for(store, CHUNKS[1][2]), hit_for(store, CHUNKS[2][2])
    out = add_neighbours(store, [first, second], "q", n_hits=2, chars=20)
    assert [h.key for h in out] == ["docA-p3-c0", "docA-p3-c1", "docA-p4-c0", "docA-p4-c1"]
    assert out[0].text.startswith("...") and out[3].text.endswith("...")
    assert len(add_neighbours(store, [first, second], "q", n_hits=1, chars=400)) == 3
    assert add_neighbours(store, [first], "q", n_hits=0, chars=400) == [first]


def test_pipeline_context_gives_neighbours_to_the_llm_and_cites_their_page(config, store):
    store_document(store)
    reply = json.dumps({"answerable": True, "answer": "It depends on both masses.",
                        "used_context": [3]})
    config = dataclasses.replace(config, neighbour_hits=1, top_k=1, score_threshold=-1.0)
    store.config = config
    pipeline = RAGPipeline(config, store=store, provider=ScriptedProvider(reply))
    question = "Newton stated a law for every pair of bodies"
    vector, context = pipeline.context(question, 11, "physics")
    assert len(vector) == 1 and len(context) == 3
    response = pipeline.ask_question(question, 11, "physics")
    assert "[3]" in pipeline.provider.prompts[0] and CHUNKS[2][2] in pipeline.provider.prompts[0]
    assert response["sources"][0]["page"] == 4


def test_neighbours_need_exact_search(config, store):
    store_document(store)
    config = dataclasses.replace(config, neighbour_hits=1, exact_search=False)
    store.config = config
    with pytest.raises(ValueError, match="exact_search"):
        RAGPipeline(config, store=store, provider=ScriptedProvider()).context("gravity")


def test_neighbour_map_is_rebuilt_after_ingest(store, tmp_path):
    store_document(store)
    assert "docA-p3-c1" in store.neighbour_rows()
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "notes.txt").write_text("Fresh notes.", encoding="utf-8")
    from rag_qa.config import DocMeta
    store.ingest(folder / "notes.txt", DocMeta("notes.txt", 11, "physics", "Notes"))
    assert len(store.neighbour_rows()) == len(CHUNKS) + 1
