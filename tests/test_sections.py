"""End-of-chapter section labels and the optional penalty for exercise chunks (Sprint 3)."""
import dataclasses

import pytest

from rag_qa.chunking import Chunk, chunk_pages, label_sections
from rag_qa.config import DocMeta
from rag_qa.ingest import Page
from rag_qa.retrieve import retrieve, search

PHYSICS = DocMeta("chapter.txt", 11, "physics", "Fluids")


def sections(chunks):
    return [(c.page, c.section) for c in chunks]


def test_body_text_stays_body():
    chunks = label_sections([Chunk(1, 0, "Pressure increases with depth."),
                             Chunk(2, 0, "The summary of a chapter is useful.")])
    assert sections(chunks) == [(1, "body"), (2, "body")]


def test_headings_start_sections_and_later_pages_continue_them():
    chunks = label_sections([
        Chunk(1, 0, "Pressure is force per area."),
        Chunk(1, 1, "SUMMARY 1. Pressure is a scalar. 2. It increases with depth."),
        Chunk(2, 0, "3. Liquids flow."),
        Chunk(2, 1, "POINTS TO PONDER 1. Pressure is not a vector."),
        Chunk(3, 0, "EXERCISES 9.1 Explain why blood pressure is higher in the feet."),
        Chunk(4, 0, "9.2 A tank holds water. ADDITIONAL EXERCISES 9.3 Find the force."),
    ])
    assert sections(chunks) == [(1, "body"), (1, "summary"), (2, "summary"),
                                (2, "points_to_ponder"), (3, "exercises"), (4, "exercises")]


def test_a_chunk_with_a_heading_takes_the_section_covering_most_of_it():
    body = "Viscosity resists flow between layers of a liquid. " * 4
    short_tail = label_sections([Chunk(1, 0, body + "SUMMARY 1. Fluids flow.")])
    long_tail = label_sections([Chunk(1, 0, "Last line. SUMMARY " + body)])
    assert short_tail[0].section == "body" and long_tail[0].section == "summary"
    # Either way the next chunk on the page is in the summary.
    pair = label_sections([Chunk(1, 0, body + "SUMMARY 1. Fluids flow."),
                           Chunk(1, 1, "2. Pressure acts equally in all directions.")])
    assert sections(pair) == [(1, "body"), (1, "summary")]


def test_a_summary_box_inside_the_exercises_does_not_carry_to_the_next_page():
    # The Class 8 book prints its "Snapshots" summary box on the first exercise page.
    chunks = label_sections([
        Chunk(15, 0, "Keep the curiosity alive 1. Choose the correct statement."),
        Chunk(15, 1, "Snapshots Pressure is defined as force per unit area."),
        Chunk(16, 0, "(iii) A water tank is placed on the roof of a building."),
    ])
    assert sections(chunks) == [(15, "exercises"), (15, "summary"), (16, "exercises")]


def test_mixed_case_contents_box_is_not_a_heading():
    chunks = label_sections([Chunk(1, 0, "9.6 Surface tension Summary Points to ponder Exercises")])
    assert chunks[0].section == "body"


def test_chunk_pages_labels_without_moving_chunk_boundaries():
    pages = [Page(1, "Pressure increases with depth."), Page(2, "EXERCISES\n9.1 Explain why.")]
    chunks = chunk_pages(pages, size=200, overlap=40)
    assert [(c.page, c.index, c.text) for c in chunks] == [
        (1, 0, "Pressure increases with depth."), (2, 0, "EXERCISES 9.1 Explain why.")]
    assert [c.section for c in chunks] == ["body", "exercises"]


def add_chapter(store, tmp_path):
    # The exercise repeats the question's words, so it outscores the explanation.
    text = ("Pressure in a liquid increases with depth because of the weight of liquid above.\n\n"
            "EXERCISES 9.1 Why does pressure in a liquid increase with depth?")
    path = tmp_path / PHYSICS.filename
    path.write_text(text, encoding="utf-8")
    store.config = dataclasses.replace(store.config, chunk_size=90, chunk_overlap=0)
    assert store.ingest(path, PHYSICS).status == "added"


def test_sections_are_stored_and_returned(store, tmp_path):
    add_chapter(store, tmp_path)
    stored = store.collection.get(include=["metadatas"])["metadatas"]
    assert sorted(meta["section"] for meta in stored) == ["body", "exercises"]
    hits = retrieve(store, "Why does pressure in a liquid increase with depth?")
    assert {h.section for h in hits} == {"body", "exercises"}


def test_penalty_ranks_exercises_lower_but_keeps_their_scores(store, tmp_path):
    add_chapter(store, tmp_path)
    question = "Why does pressure in a liquid increase with depth?"
    plain = retrieve(store, question)
    assert plain[0].section == "exercises"
    store.config = dataclasses.replace(store.config, section_penalty=0.5)
    demoted = retrieve(store, question)
    assert [h.section for h in demoted] == ["body", "exercises"]
    assert {h.key: h.score for h in demoted} == {h.key: h.score for h in plain}


def test_penalty_needs_exact_search(store, tmp_path):
    add_chapter(store, tmp_path)
    store.config = dataclasses.replace(store.config, section_penalty=0.1, exact_search=False)
    with pytest.raises(ValueError, match="exact_search"):
        search(store, "pressure")


def test_chunks_indexed_without_a_section_count_as_body(store, tmp_path):
    add_chapter(store, tmp_path)
    for meta in store.snapshot().metadatas:   # as an index built before Sprint 3 reads
        meta.pop("section", None)
    store.config = dataclasses.replace(store.config, section_penalty=0.5)
    assert {h.section for h in retrieve(store, "pressure depth")} == {"body"}
