"""Unit tests for core.vector_store using a lightweight mock embedder."""

import math

import pytest

from core.vector_store import VectorStore, get_collection_name


def _keyword_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 4-D embedding for fast offline vector-store tests."""
    vocab = ("python", "streamlit", "rag", "finance")
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vec = [float(low.count(word)) for word in vocab]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def test_get_collection_name_is_deterministic_and_safe():
    name = get_collection_name("AbCdEf1234567890" * 4)
    assert name.startswith("doc_")
    assert name == get_collection_name("AbCdEf1234567890" * 4)
    assert name.replace("_", "").isalnum()


def test_index_reuse_and_query_metadata(tmp_path):
    calls = 0

    def counting_embed(texts: list[str]) -> list[list[float]]:
        nonlocal calls
        calls += 1
        return _keyword_embed(texts)

    store = VectorStore(persist_dir=tmp_path / "chroma", embed_fn=counting_embed)
    file_hash = "a" * 64
    chunks = [
        {"id": "p1_c0", "text": "Python and Streamlit power the interface.", "page": 1},
        {"id": "p2_c0", "text": "RAG retrieves relevant context chunks.", "page": 2},
    ]

    first = store.index_chunks(file_hash=file_hash, doc_name="guide.pdf", chunks=chunks)
    assert first["reused"] is False
    assert first["chunk_count"] == 2
    assert calls == 1

    # Re-indexing the same document hash should skip re-embedding
    second = store.index_chunks(file_hash=file_hash, doc_name="guide.pdf", chunks=chunks)
    assert second["reused"] is True
    assert second["chunk_count"] == 2
    assert calls == 1

    matches = store.query(file_hash=file_hash, query_text="RAG context", top_k=2)
    assert len(matches) == 2
    assert matches[0]["id"] == "p2_c0"
    assert matches[0]["page"] == 2
    assert matches[0]["metadata"]["doc_name"] == "guide.pdf"
    assert "distance" in matches[0]


def test_documents_are_isolated_by_hash(tmp_path):
    store = VectorStore(persist_dir=tmp_path / "chroma", embed_fn=_keyword_embed)
    hash_a = "1" * 64
    hash_b = "2" * 64

    store.index_chunks(
        file_hash=hash_a,
        doc_name="doc_a.pdf",
        chunks=[{"id": "p1_c0", "text": "Python RAG guide document A.", "page": 1}],
    )
    store.index_chunks(
        file_hash=hash_b,
        doc_name="doc_b.pdf",
        chunks=[{"id": "p1_c0", "text": "Finance budget report document B.", "page": 1}],
    )

    res_a = store.query(file_hash=hash_a, query_text="finance", top_k=5)
    res_b = store.query(file_hash=hash_b, query_text="python", top_k=5)

    assert len(res_a) == 1
    assert res_a[0]["metadata"]["doc_name"] == "doc_a.pdf"
    assert len(res_b) == 1
    assert res_b[0]["metadata"]["doc_name"] == "doc_b.pdf"


def test_query_missing_collection_raises(tmp_path):
    store = VectorStore(persist_dir=tmp_path / "chroma", embed_fn=_keyword_embed)
    with pytest.raises(KeyError):
        store.query(file_hash="f" * 64, query_text="hello")


def test_delete_collection(tmp_path):
    store = VectorStore(persist_dir=tmp_path / "chroma", embed_fn=_keyword_embed)
    file_hash = "9" * 64
    store.index_chunks(
        file_hash=file_hash,
        doc_name="temp.pdf",
        chunks=[{"id": "p1_c0", "text": "Temporary Python chunk.", "page": 1}],
    )
    store.delete_collection(file_hash)
    with pytest.raises(KeyError):
        store.query(file_hash=file_hash, query_text="python")
