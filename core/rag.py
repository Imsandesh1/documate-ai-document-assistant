"""Retrieval-Augmented Generation (RAG) pipeline for DocuMate.

Separates retrieval and prompt construction from both the Ollama client and
the Streamlit UI so the logic can be unit-tested cleanly.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from config import RAG_MAX_DISTANCE, TOP_K
from core.llm import generate

NOT_FOUND_MESSAGE = (
    "I couldn't find enough information about that in the uploaded document."
)

SYSTEM_PROMPT = (
    "You are DocuMate, a helpful document assistant. "
    "Answer ONLY using the context provided below. "
    "If the answer is not clearly present in the context, respond with: "
    f'"{NOT_FOUND_MESSAGE}" '
    "Be concise and do not invent information."
)

LLMCallable = Callable[[List[Dict[str, str]]], str]


def extract_source_pages(chunks: List[Dict[str, Any]]) -> List[int]:
    """Return a sorted list of unique page numbers from retrieved chunks."""
    pages = {int(chunk["page"]) for chunk in chunks if chunk.get("page") is not None}
    return sorted(pages)


def build_rag_prompt(
    question: str,
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build chat messages containing grounded context labeled by page."""
    context_blocks: List[str] = []
    for chunk in chunks:
        page = chunk.get("page")
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        label = f"[Page {page}]" if page is not None else "[Document]"
        context_blocks.append(f"{label}\n{text}")

    context = "\n\n---\n\n".join(context_blocks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question.strip()}",
        },
    ]


def answer_question(
    question: str,
    file_hash: str,
    vector_store: Any,
    llm_fn: Optional[LLMCallable] = None,
    top_k: int = TOP_K,
    max_distance: float = RAG_MAX_DISTANCE,
) -> Dict[str, Any]:
    """Retrieve relevant chunks for ``question`` and generate a grounded answer.

    If no document is indexed, no chunks are retrieved, or the closest match is
    beyond ``max_distance``, returns ``NOT_FOUND_MESSAGE`` without calling the LLM.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    if not file_hash:
        raise ValueError("Please upload and process a PDF document first.")

    try:
        retrieved = vector_store.query(
            file_hash=file_hash,
            query_text=cleaned_question,
            top_k=top_k,
        )
    except KeyError:
        return {
            "answer": "No indexed content was found for this document. Please re-upload the PDF.",
            "sources": [],
            "chunks": [],
            "found": False,
        }

    if not retrieved:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "chunks": [],
            "found": False,
        }

    best_distance = float(retrieved[0]["distance"])
    if best_distance > max_distance:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "chunks": retrieved,
            "found": False,
        }

    # Keep only chunks within the relevance cutoff for cleaner prompts & citations
    relevant_chunks = [c for c in retrieved if float(c["distance"]) <= max_distance]
    messages = build_rag_prompt(cleaned_question, relevant_chunks)

    call_llm = llm_fn or generate
    answer_text = call_llm(messages)
    sources = extract_source_pages(relevant_chunks)

    # If the LLM itself explicitly reports the answer isn't in the context,
    # avoid showing misleading citations.
    not_found_lower = NOT_FOUND_MESSAGE.lower().rstrip(".")
    model_declined = not_found_lower in answer_text.lower()

    return {
        "answer": answer_text,
        "sources": [] if model_declined else sources,
        "chunks": relevant_chunks,
        "found": not model_declined,
    }
