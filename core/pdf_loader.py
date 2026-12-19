"""PDF validation and page-by-page text extraction using PyMuPDF.

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Dict, List, Union

import pymupdf  # PyMuPDF

from config import MAX_FILE_MB, MAX_PAGES, MIN_TOTAL_TEXT_CHARS

logger = logging.getLogger(__name__)


class PDFError(Exception):
    """Base exception for user-facing PDF validation and extraction errors."""


class InvalidFileTypeError(PDFError):
    """Raised when the uploaded file is not a valid PDF."""


class FileTooLargeError(PDFError):
    """Raised when the uploaded file exceeds the maximum allowed size."""


class EmptyPDFError(PDFError):
    """Raised when the file is empty or the PDF contains no pages."""


class EncryptedPDFError(PDFError):
    """Raised when the PDF is password-protected / encrypted."""


class CorruptedPDFError(PDFError):
    """Raised when the PDF cannot be opened or parsed."""


class TooManyPagesError(PDFError):
    """Raised when the PDF exceeds the maximum allowed page count."""


class ScannedPDFError(PDFError):
    """Raised when a PDF contains no (or nearly no) extractable text."""


def _validate_extension(filename: str) -> None:
    if not filename or not filename.lower().endswith(".pdf"):
        raise InvalidFileTypeError("Only PDF files (.pdf) are supported.")


def _validate_size(size_bytes: int, max_mb: int = MAX_FILE_MB) -> None:
    if size_bytes == 0:
        raise EmptyPDFError("The uploaded file is empty.")
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"File is too large ({size_bytes / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {max_mb} MB."
        )


def _has_pdf_header(data: bytes) -> bool:
    """Check the first KB for the standard PDF magic header (%PDF-)."""
    return b"%PDF-" in data[:1024]


def extract_pages_from_path(
    file_path: Union[str, Path],
    max_file_mb: int = MAX_FILE_MB,
    max_pages: int = MAX_PAGES,
    min_total_chars: int = MIN_TOTAL_TEXT_CHARS,
) -> List[Dict[str, Union[int, str]]]:
    """Validate and extract text page by page from a PDF file on disk.

    Returns a list of dicts: ``[{"page": 1, "text": "..."}, ...]``.
    Page numbers are 1-based for display and citations.
    """
    path = Path(file_path)
    _validate_extension(path.name)

    if not path.exists():
        raise CorruptedPDFError("The PDF file could not be found.")

    _validate_size(path.stat().st_size, max_mb=max_file_mb)

    with path.open("rb") as f:
        header = f.read(1024)
    if not _has_pdf_header(header):
        raise InvalidFileTypeError("This file does not appear to be a valid PDF.")

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        logger.exception("Failed to open PDF: %s", path.name)
        raise CorruptedPDFError(
            "Could not open this PDF. The file may be corrupted."
        ) from exc

    with doc:
        if doc.is_encrypted:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please unlock it before uploading."
            )

        page_count = doc.page_count
        if page_count == 0:
            raise EmptyPDFError("This PDF contains no pages.")

        if page_count > max_pages:
            raise TooManyPagesError(
                f"This PDF has {page_count} pages, which exceeds the "
                f"maximum of {max_pages} pages."
            )

        pages: List[Dict[str, Union[int, str]]] = []
        total_chars = 0

        for index in range(page_count):
            try:
                page = doc.load_page(index)
                text = page.get_text("text").strip()
            except Exception as exc:
                logger.exception(
                    "Failed to extract text from page %d of %s", index + 1, path.name
                )
                raise CorruptedPDFError(
                    f"Could not read page {index + 1}. The PDF may be corrupted."
                ) from exc

            total_chars += len(text)
            pages.append({"page": index + 1, "text": text})

    if total_chars < min_total_chars:
        raise ScannedPDFError(
            "No extractable text was found in this PDF. "
            "Scanned or image-only PDFs (OCR) are not supported yet."
        )

    return pages


def extract_pages_from_upload(
    uploaded_file: BinaryIO,
    filename: str,
    max_file_mb: int = MAX_FILE_MB,
    max_pages: int = MAX_PAGES,
    min_total_chars: int = MIN_TOTAL_TEXT_CHARS,
) -> List[Dict[str, Union[int, str]]]:
    """Validate and extract text from an uploaded file-like object.

    Saves the upload to a temporary file for PyMuPDF processing and deletes
    the temporary file immediately afterward for privacy.
    """
    _validate_extension(filename)

    data = uploaded_file.read()
    _validate_size(len(data), max_mb=max_file_mb)

    if not _has_pdf_header(data):
        raise InvalidFileTypeError("This file does not appear to be a valid PDF.")

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(data)
            temp_path = tmp.name

        return extract_pages_from_path(
            temp_path,
            max_file_mb=max_file_mb,
            max_pages=max_pages,
            min_total_chars=min_total_chars,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Could not remove temporary file: %s", temp_path)
