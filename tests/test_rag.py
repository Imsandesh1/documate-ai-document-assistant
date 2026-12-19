"""Unit tests for core.rag (mocked vector store & LLM, no Ollama required)."""

from unittest.mock import MagicMock

import pytest

from core.rag import (
    NOT_FOUND_MESSAGE,
    answer_question,
    build_rag_prompt,
    extract_source_pages,
)


def test_extract_source_pages_sorted_and_unique():
    chunks = [
        {"page": 5, "text": "a"},
        {"page": 2, "text": "b"},
        {"page": 5, "text": "c"},
        {"page": 1, "text": "d"},
    ]
    assert extract_source_pages(chunks) == [1, 2, 5]


def test_build_rag_prompt_contains_page_labels_and_question():
    chunks = [
        {"page": 2, "text": "DocuMate uses ChromaDB for vector storage."},
        {"page": 4, "text": "OCR is out of scope for the initial version."},
    ]
    messages = build_rag_prompt("What vector DB is used?", chunks)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "[Page 2]" in messages[1]["content"]
    assert "ChromaDB" in messages[1]["content"]
    assert "What vector DB is used?" in messages[1]["content"]


def test_answer_question_returns_grounded_answer_and_sources():
    fake_store = MagicMock()
    fake_store.query.return_value = [
        {
            "id": "p2_c0",
            "page": 2,
            "text": "DocuMate uses PyMuPDF and ChromaDB.",
            "distance": 0.25,
        },
        {
            "id": "p3_c1",
            "page": 3,
            "text": "ChromaDB stores embeddings.",
            "distance": 0.35,
        },
        {
            "id": "p6_c0",
            "page": 6,
            "text": "Unrelated tail chunk.",
            "distance": 0.90,
        },
    ]

    captured = []

    def fake_llm(messages):
        captured.append(messages)
        return "It uses ChromaDB."

    result = answer_question(
        question="Which vector database does DocuMate use?",
        file_hash="a" * 64,
        vector_store=fake_store,
        llm_fn=fake_llm,
        max_distance=0.75,
    )

    assert len(captured) == 1
    assert "Unrelated tail chunk" not in captured[0][1]["content"]
    assert result["found"] is True
    assert result["answer"] == "It uses ChromaDB."
    assert result["sources"] == [2, 3]


def test_answer_question_skips_llm_when_distance_too_high():
    fake_store = MagicMock()
    fake_store.query.return_value = [
        {
            "id": "p1_c0",
            "page": 1,
            "text": "Completely unrelated text.",
            "distance": 0.92,
        }
    ]
    fake_llm = MagicMock()

    result = answer_question(
        question="What is the capital of Mars?",
        file_hash="a" * 64,
        vector_store=fake_store,
        llm_fn=fake_llm,
        max_distance=0.75,
    )

    fake_llm.assert_not_called()
    assert result["found"] is False
    assert result["answer"] == NOT_FOUND_MESSAGE
    assert result["sources"] == []


def test_answer_question_handles_missing_collection():
    fake_store = MagicMock()
    fake_store.query.side_effect = KeyError("missing")
    fake_llm = MagicMock()

    result = answer_question(
        question="Hello?",
        file_hash="b" * 64,
        vector_store=fake_store,
        llm_fn=fake_llm,
    )

    fake_llm.assert_not_called()
    assert result["found"] is False
    assert result["sources"] == []


def test_answer_question_rejects_empty_question():
    fake_store = MagicMock()
    with pytest.raises(ValueError, match="enter a question"):
        answer_question("   ", file_hash="a" * 64, vector_store=fake_store)


def test_answer_question_hides_sources_when_model_declines():
    fake_store = MagicMock()
    fake_store.query.return_value = [
        {"id": "p1_c0", "page": 1, "text": "Some text.", "distance": 0.40}
    ]

    result = answer_question(
        question="Unanswerable question?",
        file_hash="a" * 64,
        vector_store=fake_store,
        llm_fn=lambda _msgs: NOT_FOUND_MESSAGE,
        max_distance=0.75,
    )

    assert result["found"] is False
    assert result["sources"] == []
