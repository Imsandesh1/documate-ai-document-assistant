"""Embeddings and persistent ChromaDB storage for DocuMate.

Each uploaded document gets its own ChromaDB collection named after its SHA-256
file hash, so chunks from different documents never mix. Re-uploading the same
document reuses the existing collection instead of re-embedding it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import chromadb

from config import CHROMA_DIR, EMBED_MODEL, TOP_K

logger = logging.getLogger(__name__)


def get_collection_name(file_hash: str) -> str:
    """Build a valid, deterministic ChromaDB collection name from a file hash."""
    cleaned = "".join(ch for ch in file_hash.lower() if ch.isalnum())
    if len(cleaned) < 8:
        raise ValueError("file_hash must contain at least 8 alphanumeric characters.")
    return f"doc_{cleaned[:24]}"


def load_embedding_model(model_name: str = EMBED_MODEL) -> Any:
    """Load and return the local Sentence Transformers embedding model."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model: %s", model_name)
    return SentenceTransformer(model_name)


class VectorStore:
    """Thin wrapper around a local persistent ChromaDB client."""

    def __init__(
        self,
        persist_dir: Union[str, Path] = CHROMA_DIR,
        model: Any = None,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
        model_name: str = EMBED_MODEL,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.model_name = model_name
        self._model = model
        self._embed_fn = embed_fn

    def _embed(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(texts)

        if self._model is None:
            self._model = load_embedding_model(self.model_name)

        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def _get_existing_collection(self, collection_name: str) -> Optional[Any]:
        existing_names = {
            c.name if hasattr(c, "name") else str(c)
            for c in self.client.list_collections()
        }
        if collection_name not in existing_names:
            return None
        return self.client.get_collection(name=collection_name)

    def index_chunks(
        self,
        file_hash: str,
        doc_name: str,
        chunks: List[Dict[str, Union[int, str]]],
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Embed and store chunks in a document-specific collection.

        If a non-empty collection already exists for ``file_hash``, re-embedding
        is skipped and ``reused=True`` is returned.
        """
        collection_name = get_collection_name(file_hash)
        existing = self._get_existing_collection(collection_name)
        if existing is not None and existing.count() > 0:
            logger.info(
                "Reusing existing collection %s (%d chunks)",
                collection_name,
                existing.count(),
            )
            return {
                "collection_name": collection_name,
                "chunk_count": existing.count(),
                "reused": True,
            }

        if not chunks:
            raise ValueError("Cannot index an empty list of chunks.")

        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "doc_name": doc_name,
                "file_hash": file_hash,
                "embed_model": self.model_name,
            },
        )

        # Store in batches so larger documents stay responsive
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [str(c["id"]) for c in batch]
            texts = [str(c["text"]) for c in batch]
            metadatas = [
                {
                    "page": int(c["page"]),
                    "doc_name": doc_name,
                    "chunk_id": str(c["id"]),
                }
                for c in batch
            ]
            embeddings = self._embed(texts, batch_size=batch_size)

            collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return {
            "collection_name": collection_name,
            "chunk_count": collection.count(),
            "reused": False,
        }

    def query(
        self,
        file_hash: str,
        query_text: str,
        top_k: int = TOP_K,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k most similar chunks from one document's collection."""
        cleaned = (query_text or "").strip()
        if not cleaned:
            return []

        collection_name = get_collection_name(file_hash)
        collection = self._get_existing_collection(collection_name)
        if collection is None:
            raise KeyError(
                f"No indexed collection found for document hash {file_hash[:12]}."
            )

        count = collection.count()
        if count == 0:
            return []

        query_embedding = self._embed([cleaned])[0]
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        matches: List[Dict[str, Any]] = []
        for idx, doc_id in enumerate(ids):
            meta = metadatas[idx] or {}
            matches.append(
                {
                    "id": doc_id,
                    "text": documents[idx],
                    "page": meta.get("page"),
                    "distance": float(distances[idx]),
                    "metadata": meta,
                }
            )
        return matches

    def delete_collection(self, file_hash: str) -> None:
        """Delete a document's collection if it exists."""
        collection_name = get_collection_name(file_hash)
        if self._get_existing_collection(collection_name) is not None:
            self.client.delete_collection(name=collection_name)
