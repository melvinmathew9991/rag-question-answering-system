"""Reading PDF, DOCX and TXT files into clean page text."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Page:
    """Text of one page. `number` is the PDF page, counting from 1, or -1 if the format has no pages."""

    number: int
    text: str


class IngestionError(Exception):
    """Base class for problems that stop a file from being indexed."""


class EmptyDocumentError(IngestionError):
    """The file opened but contains no usable text."""


class ExtractionError(IngestionError):
    """The file is missing, damaged, locked or not supported."""


LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


def clean_text(text: str) -> str:
    """Repair common PDF problems without changing the meaning."""
    for symbol, letters in LIGATURES.items():
        text = text.replace(symbol, letters)
    text = text.replace("­", "").replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)       # join words split across lines
    text = re.sub(r"Reprint\s+20\d\d-\d\d", " ", text)      # NCERT page footer
    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path: Path) -> list[Page]:
    """Read a PDF one page at a time, keeping paragraphs as separate lines."""
    import pymupdf

    pages = []
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ExtractionError("PDF is password protected")
        for number in range(1, pdf.page_count + 1):
            page = pdf[number - 1]
            blocks = [clean_text(b[4]) for b in page.get_text("blocks") if b[6] == 0]
            pages.append(Page(number, "\n".join(block for block in blocks if block)))
    return pages


def read_docx(path: Path) -> list[Page]:
    """Read DOCX paragraphs and table cells. Word files do not store fixed page numbers."""
    from docx import Document

    document = Document(str(path))
    lines = [p.text for p in document.paragraphs]
    lines += [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    return [Page(-1, "\n".join(clean_text(line) for line in lines if line.strip()))]


def read_txt(path: Path) -> list[Page]:
    """Read a UTF-8 text file. Blank lines separate paragraphs."""
    paragraphs = re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig"))
    return [Page(-1, "\n".join(clean_text(p) for p in paragraphs if p.strip()))]


READERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt}


def load_document(path: Path) -> list[Page]:
    """Return the pages that contain text, or raise a clear ingestion error."""
    path = Path(path)
    if not path.exists():
        raise ExtractionError("File not found")
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ExtractionError(f"Unsupported file type: {path.suffix or 'none'}")
    if path.stat().st_size == 0:
        raise EmptyDocumentError("File is empty (0 bytes)")
    try:
        pages = [page for page in reader(path) if page.text.strip()]
    except IngestionError:
        raise
    except Exception as error:
        raise ExtractionError(f"Could not read the file ({type(error).__name__})") from error
    if not pages:
        raise EmptyDocumentError("No text found. A scanned document would need OCR.")
    return pages


def make_doc_id(pages: list[Page]) -> str:
    """Create an ID from the text itself, ignoring case and spacing."""
    text = " ".join(" ".join(page.text for page in pages).lower().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
