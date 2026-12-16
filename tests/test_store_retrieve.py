from pathlib import Path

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
