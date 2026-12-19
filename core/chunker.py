"""Page-aware text chunking for RAG.

This module has no Streamlit dependency so it can be unit-tested directly.
Chunks never cross page boundaries so page citations stay accurate.
"""

from __future__ import annotations

from typing import Dict, List, Union

from config import CHUNK_OVERLAP, CHUNK_SIZE


def _find_split_point(text: str, start: int, end: int) -> int:
    """Prefer splitting at a natural boundary (newline, sentence, or space)."""
    if end >= len(text):
        return len(text)

    window = text[start:end]
    min_cut = len(window) // 2

    # Try paragraph break, line break, sentence end, then space
    for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = window.rfind(sep, min_cut)
        if pos != -1:
            return start + pos + len(sep)

    return end


def chunk_text(
    text: str,
    page: int,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Union[int, str]]]:
    """Split a single page's text into overlapping chunks.

    Returns a list of dicts: ``[{"id": "p1_c0", "text": "...", "page": 1}, ...]``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    chunks: List[Dict[str, Union[int, str]]] = []
    start = 0
    chunk_index = 0
    text_len = len(cleaned)

    while start < text_len:
        raw_end = min(start + chunk_size, text_len)
        end = _find_split_point(cleaned, start, raw_end)
        piece = cleaned[start:end].strip()

        if piece:
            chunks.append(
                {
                    "id": f"p{page}_c{chunk_index}",
                    "text": piece,
                    "page": page,
                }
            )
            chunk_index += 1

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: List[Dict[str, Union[int, str]]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Union[int, str]]]:
    """Chunk a list of extracted PDF pages while preserving page numbers."""
    all_chunks: List[Dict[str, Union[int, str]]] = []
    for page_entry in pages:
        page_num = int(page_entry["page"])
        text = str(page_entry.get("text", ""))
        all_chunks.extend(
            chunk_text(
                text=text,
                page=page_num,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
