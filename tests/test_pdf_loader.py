"""Tests for PDF loading (text extraction + OCR fallback)."""

from pathlib import Path

import pytest

pytest.importorskip("pypdf")

from pypdf import PdfReader, PdfWriter  # noqa: E402

from src.pdf_loader import load_pdf_documents, needs_ocr, ocr_available  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_needs_ocr_detects_sparse_pages():
    assert needs_ocr("")
    assert needs_ocr("  a b  ")
    assert not needs_ocr("word " * 20)


def test_ocr_available_returns_bool():
    assert isinstance(ocr_available(), bool)


def test_load_pdf_documents_extracts_text_and_metadata(tmp_path):
    reader = PdfReader(str(ROOT / "docs" / "dspy.pdf"))
    writer = PdfWriter()
    writer.add_page(reader.pages[3])
    out = tmp_path / "page4.pdf"
    with open(out, "wb") as fh:
        writer.write(fh)

    docs = load_pdf_documents(out, file_name="paper.pdf")

    assert len(docs) == 1
    assert docs[0].metadata["file_name"] == "paper.pdf"
    assert docs[0].metadata["source"] == "paper.pdf"
    assert docs[0].metadata["page_label"] == "1"
    assert "signature" in docs[0].get_content().lower()


def test_load_pdf_documents_uses_ocr_engine_for_blank_pages(tmp_path):
    pytest.importorskip("pypdfium2")
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = tmp_path / "blank.pdf"
    with open(out, "wb") as fh:
        writer.write(fh)

    calls = []

    def fake_engine(image):
        calls.append(image.shape)
        return [
            [[[0, 0], [1, 0], [1, 1], [0, 1]], "Recovered scanned text from OCR engine", 0.99]
        ], None

    docs = load_pdf_documents(out, file_name="blank.pdf", ocr_engine=fake_engine)

    assert len(docs) == 1
    assert docs[0].metadata["page_label"] == "1"
    assert "Recovered scanned text" in docs[0].get_content()
    assert calls and len(calls[0]) == 3
