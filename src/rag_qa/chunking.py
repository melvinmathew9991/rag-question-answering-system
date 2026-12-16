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
    return [
        Chunk(page.number, index, text)
        for page in pages
        for index, text in enumerate(chunk_text(page.text, size, overlap))
    ]
