"""Unit tests for core.chunker."""

import pytest

from core.chunker import chunk_pages, chunk_text


def test_chunk_empty_and_whitespace_text():
    assert chunk_text("", page=1) == []
    assert chunk_text("   \n\t  ", page=2) == []


def test_chunk_short_text_single_chunk():
    text = "DocuMate makes reading lengthy PDFs fast and easy."
    chunks = chunk_text(text, page=3, chunk_size=200, chunk_overlap=40)
    assert len(chunks) == 1
    assert chunks[0] == {"id": "p3_c0", "text": text, "page": 3}


def test_chunk_overlap_and_page_preserved():
    words = [f"word{i}" for i in range(60)]
    text = " ".join(words)
    chunks = chunk_text(text, page=2, chunk_size=100, chunk_overlap=25)

    assert len(chunks) > 1
    assert all(c["page"] == 2 for c in chunks)
    # Chunk IDs are unique and tied to the page
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert chunks[0]["id"] == "p2_c0"

    # Adjacent chunks should share overlapping content
    overlap_found = False
    for left, right in zip(chunks, chunks[1:]):
        tail = left["text"].split()[-1]
        if tail in right["text"]:
            overlap_found = True
            break
    assert overlap_found


def test_chunk_pages_never_merges_across_pages():
    pages = [
        {"page": 1, "text": "Alpha content belongs exclusively to page one."},
        {"page": 2, "text": ""},
        {"page": 3, "text": "Omega content belongs exclusively to page three."},
    ]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 2
    assert chunks[0]["page"] == 1
    assert "Omega" not in chunks[0]["text"]
    assert chunks[1]["page"] == 3
    assert "Alpha" not in chunks[1]["text"]


def test_invalid_chunk_parameters():
    with pytest.raises(ValueError):
        chunk_text("Some text", page=1, chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("Some text", page=1, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text("Some text", page=1, chunk_size=100, chunk_overlap=-5)
