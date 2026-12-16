import pytest

from rag_qa.chunking import chunk_pages, chunk_text, split_sentences
from rag_qa.ingest import Page

SENTENCES = [f"Sentence number {n} talks about pressure and depth." for n in range(40)]
TEXT = " ".join(SENTENCES)


def test_chunks_respect_size():
    chunks = chunk_text(TEXT, size=200, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_every_sentence_is_kept_in_order():
    chunks = chunk_text(TEXT, size=200, overlap=0)
    assert " ".join(chunks) == TEXT


def test_overlap_carries_the_last_sentence_forward():
    chunks = chunk_text(TEXT, size=200, overlap=60)
    for first, second in zip(chunks, chunks[1:], strict=False):
        last_sentence = split_sentences(first, 200)[-1]
        assert second.startswith(last_sentence)


def test_no_overlap_means_no_repeats():
    chunks = chunk_text(TEXT, size=200, overlap=0)
    pieces = [s for c in chunks for s in split_sentences(c, 200)]
    assert len(pieces) == len(set(pieces)) == len(SENTENCES)


def test_long_sentence_is_cut_at_spaces():
    long_sentence = "word " * 100
    pieces = split_sentences(long_sentence.strip(), max_length=50)
    assert all(len(p) <= 50 for p in pieces)
    assert " ".join(pieces) == long_sentence.strip()


def test_chunks_never_cross_pages():
    pages = [Page(1, TEXT), Page(2, "Only page two text.")]
    chunks = chunk_pages(pages, size=200, overlap=40)
    assert chunks[-1].page == 2 and chunks[-1].text == "Only page two text."
    assert all("page two" not in c.text for c in chunks if c.page == 1)
    assert [c.index for c in chunks if c.page == 2] == [0]


@pytest.mark.parametrize("size, overlap", [(100, 100), (100, 150), (100, -1)])
def test_invalid_overlap(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([Page(1, TEXT)], size=size, overlap=overlap)
