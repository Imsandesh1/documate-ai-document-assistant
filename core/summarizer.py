"""Map-reduce document summarization using local Ollama/Gemma.

This module has no Streamlit dependency so it can be unit-tested directly.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Union

from core.llm import generate

MAX_BATCH_CHARS = 3000
MAX_BATCHES = 12

LLMCallable = Callable[[List[Dict[str, str]]], str]


def batch_chunks(
    chunks: List[Dict[str, Union[int, str]]],
    max_batch_chars: int = MAX_BATCH_CHARS,
    max_batches: int = MAX_BATCHES,
) -> List[str]:
    """Group chunks into text batches (~3,000 chars each), capped for speed.

    If a document produces more than ``max_batches`` batches, evenly spaced
    batches are sampled across the whole document so small hardware stays
    responsive while still covering the beginning, middle, and end.
    """
    batches: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        page = chunk.get("page")
        labeled = f"[Page {page}]\n{text}" if page is not None else text

        if current_parts and current_len + len(labeled) > max_batch_chars:
            batches.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

        current_parts.append(labeled)
        current_len += len(labeled)

    if current_parts:
        batches.append("\n\n".join(current_parts))

    if len(batches) > max_batches:
        step = (len(batches) - 1) / (max_batches - 1)
        indices = [round(i * step) for i in range(max_batches)]
        batches = [batches[i] for i in indices]

    return batches


def summarize_chunks(
    chunks: List[Dict[str, Union[int, str]]],
    llm_fn: Optional[LLMCallable] = None,
    max_batch_chars: int = MAX_BATCH_CHARS,
    max_batches: int = MAX_BATCHES,
) -> Dict[str, Union[str, int]]:
    """Summarize document chunks using map-reduce via the local LLM.

    Returns ``{"summary": str, "batches_processed": int}``.
    """
    if not chunks:
        raise ValueError("Cannot summarize an empty document.")

    batches = batch_chunks(
        chunks,
        max_batch_chars=max_batch_chars,
        max_batches=max_batches,
    )
    if not batches:
        raise ValueError("No readable text found in document chunks.")

    call_llm = llm_fn or generate

    # Single-batch fast path: summarize directly in one LLM call
    if len(batches) == 1:
        summary = call_llm(
            [
                {
                    "role": "system",
                    "content": (
                        "You are DocuMate, a helpful document assistant. "
                        "Summarize the provided document text clearly and concisely "
                        "using ONLY information present in the text. Present the main "
                        "ideas in understandable language."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Provide a clear summary of this document:\n\n"
                        f"{batches[0]}"
                    ),
                },
            ]
        )
        return {"summary": summary, "batches_processed": 1}

    # Map step: summarize each batch
    partial_summaries: List[str] = []
    for index, batch_text in enumerate(batches, start=1):
        part = call_llm(
            [
                {
                    "role": "system",
                    "content": (
                        "Summarize ONLY the key facts and ideas from this section of "
                        "a document. Be concise and stick strictly to the text."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Section {index} of {len(batches)}:\n\n{batch_text}"
                    ),
                },
            ]
        )
        partial_summaries.append(part)

    # Reduce step: combine batch summaries into one coherent summary
    combined = "\n\n".join(
        f"Part {i}:\n{summary}" for i, summary in enumerate(partial_summaries, start=1)
    )
    final_summary = call_llm(
        [
            {
                "role": "system",
                "content": (
                    "You are DocuMate, a helpful document assistant. "
                    "Combine the section summaries below into one clear, cohesive, "
                    "well-structured summary of the entire document. Use ONLY the "
                    "provided information and avoid repeating points."
                ),
            },
            {
                "role": "user",
                "content": f"Section summaries:\n\n{combined}",
            },
        ]
    )

    return {"summary": final_summary, "batches_processed": len(batches)}
