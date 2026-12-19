"""Unit tests for core.summarizer (mocked LLM, no Ollama required)."""

import pytest

from core.summarizer import batch_chunks, summarize_chunks


def test_batch_chunks_groups_and_caps():
    chunks = [{"id": f"p{i}_c0", "text": "A" * 600, "page": i} for i in range(1, 21)]
    batches = batch_chunks(chunks, max_batch_chars=1000, max_batches=5)
    assert len(batches) == 5
    # Even sampling should include start and end pages
    assert "[Page 1]" in batches[0]
    assert "[Page 20]" in batches[-1]


def test_summarize_single_batch_calls_llm_once():
    calls = []

    def fake_llm(messages):
        calls.append(messages)
        return "Single-batch summary."

    chunks = [{"id": "p1_c0", "text": "Short document about DocuMate.", "page": 1}]
    result = summarize_chunks(chunks, llm_fn=fake_llm, max_batch_chars=3000)

    assert len(calls) == 1
    assert result["batches_processed"] == 1
    assert result["summary"] == "Single-batch summary."


def test_summarize_multi_batch_map_reduce():
    calls = []

    def fake_llm(messages):
        calls.append(messages)
        if len(calls) <= 2:
            return f"Part summary {len(calls)}"
        return "Final combined summary."

    chunks = [
        {"id": "p1_c0", "text": "A" * 100, "page": 1},
        {"id": "p2_c0", "text": "B" * 100, "page": 2},
    ]
    result = summarize_chunks(chunks, llm_fn=fake_llm, max_batch_chars=120)

    # 2 map calls + 1 reduce call
    assert len(calls) == 3
    assert result["batches_processed"] == 2
    assert result["summary"] == "Final combined summary."
    assert "Part summary 1" in calls[2][1]["content"]
    assert "Part summary 2" in calls[2][1]["content"]


def test_summarize_empty_chunks_raises():
    with pytest.raises(ValueError):
        summarize_chunks([])
