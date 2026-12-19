"""Unit tests for core.pdf_loader."""

from io import BytesIO
from pathlib import Path

import pymupdf
import pytest

from core.pdf_loader import (
    CorruptedPDFError,
    EmptyPDFError,
    FileTooLargeError,
    InvalidFileTypeError,
    ScannedPDFError,
    TooManyPagesError,
    extract_pages_from_path,
    extract_pages_from_upload,
)

SAMPLE_PDF = Path(__file__).parent / "sample.pdf"


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create an in-memory PDF with one page per text entry."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_valid_sample_pdf():
    pages = extract_pages_from_path(SAMPLE_PDF)
    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert "DocuMate" in pages[0]["text"]
    assert pages[1]["page"] == 2
    assert "Page two" in pages[1]["text"]


def test_extract_from_upload_valid():
    pdf_bytes = _make_pdf_bytes(["Hello from page one of our test document."])
    pages = extract_pages_from_upload(BytesIO(pdf_bytes), "notes.pdf")
    assert len(pages) == 1
    assert pages[0]["page"] == 1
    assert "Hello from page one" in pages[0]["text"]


def test_reject_non_pdf_extension():
    with pytest.raises(InvalidFileTypeError):
        extract_pages_from_upload(BytesIO(b"hello world"), "notes.txt")


def test_reject_fake_pdf_content():
    with pytest.raises(InvalidFileTypeError):
        extract_pages_from_upload(BytesIO(b"not really a pdf"), "fake.pdf")


def test_reject_empty_file():
    with pytest.raises(EmptyPDFError):
        extract_pages_from_upload(BytesIO(b""), "empty.pdf")


def test_reject_corrupted_pdf():
    with pytest.raises(CorruptedPDFError):
        extract_pages_from_upload(
            BytesIO(b"%PDF-1.4\ncorrupted-garbage-bytes"), "broken.pdf"
        )


def test_reject_scanned_or_blank_pdf():
    blank_pdf = _make_pdf_bytes(["", "   "])
    with pytest.raises(ScannedPDFError):
        extract_pages_from_upload(BytesIO(blank_pdf), "scanned.pdf")


def test_reject_oversized_file():
    pdf_bytes = _make_pdf_bytes(["This document has enough text to pass."])
    with pytest.raises(FileTooLargeError):
        extract_pages_from_upload(BytesIO(pdf_bytes), "big.pdf", max_file_mb=0)


def test_reject_too_many_pages():
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one contains sample text for testing.",
            "Page two contains sample text for testing.",
            "Page three contains sample text for testing.",
        ]
    )
    with pytest.raises(TooManyPagesError):
        extract_pages_from_upload(BytesIO(pdf_bytes), "long.pdf", max_pages=2)
