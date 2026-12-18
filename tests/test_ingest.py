from pathlib import Path

import pytest

from rag_qa.ingest import (
    EmptyDocumentError,
    ExtractionError,
    Page,
    clean_text,
    decode_private_use,
    load_document,
    make_doc_id,
)


def test_clean_text_repairs_pdf_artefacts():
    text = "eﬃcient ﬁeld soft­ware pres-\nsure\x00 Reprint 2026-27   end"
    assert clean_text(text) == "efficient field software pressure end"


def test_clean_text_keeps_real_hyphens():
    assert clean_text("work-energy theorem") == "work-energy theorem"


def shifted(text: str) -> str:
    """Text as the Gravitation chapter's fonts store it: ASCII moved up by 0xF000."""
    return "".join(chr(ord(c) + 0xF000) for c in text)


def test_private_use_ascii_is_decoded():
    stored = shifted("Law of periods: T2 = K R3.")
    assert clean_text(stored) == "Law of periods: T2 = K R3."
    assert decode_private_use("π " + shifted("~") + " \uf8eb") == "π ~ \uf8eb"   # only F020-F07E


def test_decoding_can_be_switched_off_for_the_v1_parity_check():
    stored = shifted("orbit")
    assert clean_text(stored, decode=False) == stored


def test_load_document_decodes_by_default(tmp_path):
    path = write(tmp_path / "gravitation.txt", shifted("Kepler's law of areas").encode("utf-8"))
    assert load_document(path)[0].text == "Kepler's law of areas"
    assert load_document(path, decode=False)[0].text == shifted("Kepler's law of areas")


def write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_missing_file(tmp_path):
    with pytest.raises(ExtractionError, match="not found"):
        load_document(tmp_path / "nothing.pdf")


def test_unsupported_type(tmp_path):
    with pytest.raises(ExtractionError, match="Unsupported"):
        load_document(write(tmp_path / "slides.pptx", b"data"))


def test_zero_byte_file(tmp_path):
    with pytest.raises(EmptyDocumentError, match="0 bytes"):
        load_document(write(tmp_path / "empty.txt", b""))


def test_whitespace_only_file(tmp_path):
    with pytest.raises(EmptyDocumentError, match="No text"):
        load_document(write(tmp_path / "spaces.txt", b"   \n\n  "))


def test_damaged_pdf(tmp_path):
    with pytest.raises(ExtractionError, match="Could not read"):
        load_document(write(tmp_path / "damaged.pdf", b"this is not a real pdf"))


def test_txt_paragraphs(tmp_path):
    pages = load_document(write(tmp_path / "note.txt", b"First para.\n\nSecond  para."))
    assert pages == [Page(-1, "First para.\nSecond para.")]


def test_pdf_pages_are_numbered_and_blank_pages_dropped(tmp_path):
    import pymupdf

    path = tmp_path / "book.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Pressure increases with depth.")
        pdf.new_page()   # blank page
        pdf.new_page().insert_text((72, 72), "Buoyancy acts upward.")
        pdf.save(path)
    pages = load_document(path)
    assert [p.number for p in pages] == [1, 3]
    assert "Pressure increases with depth." in pages[0].text


def test_scanned_pdf_without_text_is_empty(tmp_path):
    import pymupdf

    path = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    with pytest.raises(EmptyDocumentError, match="OCR"):
        load_document(path)


def test_docx_paragraphs_and_tables(tmp_path):
    from docx import Document

    path = tmp_path / "notes.docx"
    document = Document()
    document.add_paragraph("Power is the rate of doing work.")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "1 watt = 1 joule per second"
    document.save(str(path))
    pages = load_document(path)
    assert len(pages) == 1 and pages[0].number == -1
    assert "rate of doing work" in pages[0].text and "joule per second" in pages[0].text


def test_doc_id_ignores_case_and_spacing():
    a = make_doc_id([Page(1, "Same  TEXT here")])
    b = make_doc_id([Page(7, "same text\nhere")])
    c = make_doc_id([Page(1, "different text")])
    assert a == b != c
