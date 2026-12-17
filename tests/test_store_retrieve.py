import dataclasses
from pathlib import Path

import numpy as np
import pytest

from rag_qa.config import DocMeta
from rag_qa.retrieve import Hit, build_filter, is_near_copy, retrieve

PHYSICS = DocMeta("fluids.txt", 11, "Physics", "Fluids")
SCIENCE = DocMeta("pressure_8.txt", 8, "science", "Pressure")


def add(store, folder: Path, meta: DocMeta, text: str):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / meta.filename
    path.write_text(text, encoding="utf-8")
    return store.ingest(path, meta)


def test_add_stores_chunks_with_metadata(store, tmp_path):
    result = add(store, tmp_path, PHYSICS, "Pressure increases with depth in a liquid.")
    assert (result.status, result.chunks) == ("added", 1)
    meta = store.collection.get(include=["metadatas"])["metadatas"][0]
    assert meta["class_id"] == 11 and meta["subject"] == "physics" and meta["page"] == -1


def test_duplicate_text_is_not_stored_twice(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Pressure increases with depth.")
    copy = DocMeta("renamed.txt", 11, "physics", "Fluids")
    result = add(store, tmp_path, copy, "PRESSURE  increases with depth.")
    assert result.status == "duplicate" and "fluids.txt" in result.detail
    assert store.count() == 1


def test_updated_file_replaces_the_old_version(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Version one of the notes.")
    result = add(store, tmp_path, PHYSICS, "Version two of the notes, corrected.")
    assert result.status == "updated"
    assert store.collection.get()["documents"] == ["Version two of the notes, corrected."]


def test_bad_files_are_reported_not_raised(store, tmp_path):
    assert add(store, tmp_path, DocMeta("e.txt", 11, "physics", "x"), "").status == "empty"
    assert add(store, tmp_path, DocMeta("s.pptx", 11, "physics", "x"), "x").status == "failed"
    assert store.count() == 0


def test_storage_error_leaves_no_half_document(store, tmp_path, monkeypatch):
    calls = []

    def failing_add(**kwargs):
        calls.append(1)
        raise RuntimeError("disk full")

    long_text = " ".join(f"Sentence {n} about liquids." for n in range(60))
    monkeypatch.setattr(store.collection, "add", failing_add)
    result = add(store, tmp_path, PHYSICS, long_text)
    assert result.status == "failed" and "Storage error" in result.detail
    assert store.count() == 0


def test_build_filter():
    assert build_filter(None, None, None) is None
    assert build_filter(11, None, None) == {"class_id": 11}
    assert build_filter("8", " Science ", "a.pdf") == {
        "$and": [{"class_id": 8}, {"subject": "science"}, {"document": "a.pdf"}]}


def test_filters_keep_classes_apart(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Liquid pressure increases with depth below the surface.")
    add(store, tmp_path, SCIENCE, "Liquids exert pressure on the walls of their container.")
    question = "How does liquid pressure change?"
    assert {h.document for h in retrieve(store, question, 11, "physics")} == {"fluids.txt"}
    assert {h.document for h in retrieve(store, question, 8, "science")} == {"pressure_8.txt"}
    assert retrieve(store, question, 12, "biology") == []
    assert len(retrieve(store, question)) == 2


def test_results_are_ranked_best_first(store, tmp_path):
    text = "Buoyancy pushes objects up.\n\nPressure increases with depth in a liquid."
    add(store, tmp_path, PHYSICS, text)
    hits = retrieve(store, "pressure depth liquid", 11, "physics")
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_empty_store_returns_nothing(store):
    assert retrieve(store, "anything") == []


def test_near_copies_are_removed():
    kept = [Hit("pressure increases with depth in a liquid", "a", 1, "c", 0.9)]
    assert is_near_copy("Pressure increases with depth in a liquid", kept)
    assert not is_near_copy("buoyancy acts upward on floating bodies", kept)


# ---------------------------------------------------------------- exact search (Sprint 3)

NOTES = ("Pressure increases with depth in a liquid.\n\nBuoyancy pushes floating objects up.\n\n"
         "Bernoulli's principle relates pressure and speed along a streamline.\n\n"
         "Viscosity is the internal friction of a fluid.")


def use_search(store, exact: bool):
    store.config = dataclasses.replace(store.config, exact_search=exact)
    return store


def test_exact_search_is_the_default(store):
    assert store.config.exact_search is True


def test_exact_search_matches_brute_force(store, tmp_path):
    add(store, tmp_path, PHYSICS, NOTES)
    add(store, tmp_path, SCIENCE, "Liquids exert pressure on the walls of their container.")
    question = "How does pressure change with depth?"
    records = store.collection.get(include=["documents", "metadatas", "embeddings"])
    query = np.array(store.embedder.embed_query(question))
    expected = sorted(
        ((float(np.dot(vector, query)), text) for text, meta, vector in zip(
            records["documents"], records["metadatas"], records["embeddings"], strict=True)
         if meta["class_id"] == 11),
        key=lambda pair: -pair[0])
    hits = retrieve(store, question, 11, "physics")
    assert [h.text for h in hits] == [text for _, text in expected][:len(hits)]
    assert all(abs(h.score - score) < 1e-5 for h, (score, _) in zip(hits, expected, strict=False))


def test_exact_and_approximate_agree_on_a_small_store(store, tmp_path):
    add(store, tmp_path, PHYSICS, NOTES)
    question = "What does Bernoulli's principle relate?"
    exact = retrieve(use_search(store, True), question, 11, "physics")
    approximate = retrieve(use_search(store, False), question, 11, "physics")
    assert [h.text for h in exact] == [h.text for h in approximate]
    assert all(abs(a.score - b.score) < 1e-5 for a, b in zip(exact, approximate, strict=True))


@pytest.mark.parametrize("exact", [True, False])
def test_filters_apply_in_both_search_modes(store, tmp_path, exact):
    use_search(store, exact)
    add(store, tmp_path, PHYSICS, "Liquid pressure increases with depth below the surface.")
    add(store, tmp_path, SCIENCE, "Liquids exert pressure on the walls of their container.")
    question = "How does liquid pressure change?"
    assert {h.document for h in retrieve(store, question, 11, "Physics ")} == {"fluids.txt"}
    assert {h.document for h in retrieve(store, question, document="pressure_8.txt")} == {
        "pressure_8.txt"}
    assert retrieve(store, question, 12, "biology") == []


def test_exact_search_sees_every_change(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Version one mentions buoyancy only.")
    assert retrieve(store, "buoyancy")[0].text == "Version one mentions buoyancy only."
    add(store, tmp_path, PHYSICS, "Version two is about surface tension.")   # replaces version one
    add(store, tmp_path, SCIENCE, "Winds blow from high pressure to low pressure.")
    texts = [h.text for h in retrieve(store, "buoyancy")]
    assert "Version one mentions buoyancy only." not in texts
    assert sorted(texts) == ["Version two is about surface tension.",
                             "Winds blow from high pressure to low pressure."]


def test_exact_search_is_deterministic_across_rebuilds(config, tmp_path):
    from rag_qa.store import VectorStore

    from .conftest import FakeEmbedder

    question = "pressure in a liquid"
    results = []
    for _ in range(2):
        rebuilt = VectorStore(config, FakeEmbedder(), reset=True)
        add(rebuilt, tmp_path, PHYSICS, NOTES)
        results.append([(h.text, h.score) for h in retrieve(rebuilt, question, k=4)])
    assert results[0] == results[1]


def test_equal_scores_keep_id_order(store, tmp_path):
    for n, name in enumerate(["b.txt", "a.txt", "c.txt"]):
        add(store, tmp_path, DocMeta(name, 11, "physics", "x"), f"Same words here {'x' * n}")
    snap = store.snapshot()
    assert snap.ids == sorted(snap.ids)
    store.embedder.embed_query = lambda question: [0.0] * 256   # every score is 0
    hits = retrieve(store, "anything", k=3)
    order = {meta["document"]: i for i, meta in enumerate(snap.metadatas)}
    assert [order[h.document] for h in hits] == sorted(order[h.document] for h in hits)


def test_listing_documents_during_an_upload_does_not_hide_the_new_one(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Pressure increases with depth.")
    embed = store.embedder.embed_passages

    def embed_while_listed(texts):
        store.documents()   # GET /health and GET /documents can arrive mid-upload
        store.snapshot()
        return embed(texts)

    store.embedder.embed_passages = embed_while_listed
    add(store, tmp_path, SCIENCE, "Wind blows from high to low pressure.")
    assert len(store.snapshot().ids) == store.count() == 2


def test_store_works_after_the_last_document_is_removed(store, tmp_path):
    add(store, tmp_path, PHYSICS, "Pressure increases with depth.")
    assert store.delete_document("fluids.txt", 11, "physics") == 1
    assert store.documents() == [] and store.snapshot().ids == []
    assert retrieve(store, "pressure", 11, "physics") == []
