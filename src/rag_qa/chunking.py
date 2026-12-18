"""Sentence-aware chunking that never crosses a page boundary."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag_qa.ingest import Page


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a document."""

    page: int
    index: int
    text: str
    section: str = "body"   # body, summary, points_to_ponder or exercises (see label_sections)


# End-of-chapter headings, in the order the chapters print them. NCERT Class 11 uses capitals
# (the contents box on page 1 uses mixed case and is not matched); the Class 8 "Curiosity"
# book uses its own titles.
SECTION_ORDER = ("body", "summary", "points_to_ponder", "exercises")
SECTION_HEADINGS = re.compile(
    r"\b(?P<summary>SUMMARY|Snapshots)\b"
    r"|\b(?P<points_to_ponder>POINTS TO PONDER)\b"
    r"|\b(?P<exercises>(?:ADDITIONAL )?EXERCISES|Keep the curiosity alive"
    r"|Discover, design, and debate)\b")


def label_sections(chunks: list[Chunk]) -> list[Chunk]:
    """Give each chunk the end-of-chapter section it belongs to; chunks must be in page order.

    Within a page a heading starts its section, and a chunk that holds a heading takes the
    section that covers most of its text. A new page continues the furthest section reached
    so far, because the end matter always runs summary, points to ponder, exercises: the
    Class 8 "Snapshots" box sits inside the exercises, and the page after it is exercises.
    Chunk boundaries are not changed.
    """
    labelled: list[Chunk] = []
    furthest = current = "body"
    page = None
    for chunk in chunks:
        if chunk.page != page:
            page, current = chunk.page, furthest
        start, spans = 0, []   # (characters, section) pieces of this chunk
        for match in SECTION_HEADINGS.finditer(chunk.text):
            spans.append((match.start() - start, current))
            current, start = match.lastgroup, match.start()
            if SECTION_ORDER.index(current) > SECTION_ORDER.index(furthest):
                furthest = current
        spans.append((len(chunk.text) - start, current))
        totals: dict[str, int] = {}
        for length, section in spans:
            totals[section] = totals.get(section, 0) + length
        best = max(totals, key=lambda section: (totals[section], SECTION_ORDER.index(section)))
        labelled.append(Chunk(chunk.page, chunk.index, chunk.text, best))
    return labelled


def split_sentences(text: str, max_length: int) -> list[str]:
    """Split text at paragraph and sentence ends. Very long pieces are cut at spaces."""
    pieces = []
    for paragraph in text.split("\n"):
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph.strip()):
            while len(sentence) > max_length:
                cut = sentence.rfind(" ", 1, max_length)
                cut = cut if cut > 0 else max_length
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                pieces.append(sentence)
    return pieces


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole sentences into chunks of at most `size` characters."""
    chunks: list[str] = []
    current: list[str] = []
    for sentence in split_sentences(text, size):
        if current and len(" ".join(current + [sentence])) > size:
            chunks.append(" ".join(current))
            # Carry the last sentences forward, if they fit in the overlap and leave room.
            carried: list[str] = []
            for previous in reversed(current):
                candidate = [previous] + carried
                if (len(" ".join(candidate)) > overlap
                        or len(" ".join(candidate + [sentence])) > size):
                    break
                carried = candidate
            current = carried
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages: list[Page], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Split each page separately, so every chunk belongs to exactly one page."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    return label_sections([
        Chunk(page.number, index, text)
        for page in pages
        for index, text in enumerate(chunk_text(page.text, size, overlap))
    ])
