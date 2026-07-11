"""
VectorIndex interface + implementations.

Architecture:
  SQLite (source of truth)
       │
       ├─ FTS5 keyword search (BM25)
       │
       └─ VectorIndex interface
              ├─ SQLiteVectorIndex  (default — no extra deps)
              └─ ChromaVectorIndex  (optional — install whisper-wiki[chroma])

Retrieval uses Reciprocal Rank Fusion (RRF) to combine keyword + vector scores.
"""

from __future__ import annotations

import json
import math
import uuid
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from loguru import logger


# ─── Abstract Interface ────────────────────────────────────────────────────────

class VectorIndex(ABC):
    """Abstract vector index. Implementations must be async-compatible."""

    @abstractmethod
    async def add(self, chunks: list[dict[str, Any]]) -> None:
        """
        Add embedding chunks to the index.

        Args:
            chunks: list of {id, text, embedding: list[float], wiki_entry_id}
        """

    @abstractmethod
    async def search(
        self, query_embedding: list[float], k: int = 10
    ) -> list[tuple[str, float]]:
        """
        Search for nearest neighbours.

        Returns:
            List of (wiki_entry_id, similarity_score) sorted descending.
        """

    @abstractmethod
    async def delete(self, ids: list[str]) -> None:
        """Delete chunks by their IDs."""

    @abstractmethod
    async def update(self, chunks: list[dict[str, Any]]) -> None:
        """Delete old chunks for the given wiki_entry_ids and re-add."""


# ─── SQLite Implementation (default) ──────────────────────────────────────────

class SQLiteVectorIndex(VectorIndex):
    """
    Stores embeddings as JSON arrays in SQLite's vector_chunks table.

    Search uses brute-force cosine similarity. Suitable for wikis up to
    ~10K entries. For larger wikis, switch to ChromaVectorIndex.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        logger.info("SQLiteVectorIndex initialized (db={})", db_path)

    async def add(self, chunks: list[dict[str, Any]]) -> None:
        import aiosqlite
        async with aiosqlite.connect(self._db_path) as db:
            for chunk in chunks:
                await db.execute(
                    """
                    INSERT OR REPLACE INTO vector_chunks
                        (id, wiki_entry_id, chunk_text, embedding, chunk_index)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.get("id", str(uuid.uuid4())),
                        chunk["wiki_entry_id"],
                        chunk["text"],
                        json.dumps(chunk["embedding"]),
                        chunk.get("chunk_index", 0),
                    ),
                )
            await db.commit()

    async def search(
        self, query_embedding: list[float], k: int = 10
    ) -> list[tuple[str, float]]:
        import aiosqlite
        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        scores: dict[str, float] = {}

        async with aiosqlite.connect(self._db_path) as db:
            async with db.execute(
                "SELECT id, wiki_entry_id, embedding FROM vector_chunks"
            ) as cursor:
                async for row in cursor:
                    chunk_id, entry_id, emb_json = row
                    try:
                        emb = np.array(json.loads(emb_json), dtype=np.float32)
                        sim = float(np.dot(q_vec, emb) / (q_norm * np.linalg.norm(emb) + 1e-8))
                        # Keep best score per entry
                        if entry_id not in scores or sim > scores[entry_id]:
                            scores[entry_id] = sim
                    except Exception:
                        continue

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:k]

    async def delete(self, ids: list[str]) -> None:
        import aiosqlite
        async with aiosqlite.connect(self._db_path) as db:
            for chunk_id in ids:
                await db.execute("DELETE FROM vector_chunks WHERE id = ?", (chunk_id,))
            await db.commit()

    async def update(self, chunks: list[dict[str, Any]]) -> None:
        """Replace all chunks for the given entry IDs."""
        import aiosqlite
        entry_ids = list({c["wiki_entry_id"] for c in chunks})
        async with aiosqlite.connect(self._db_path) as db:
            for entry_id in entry_ids:
                await db.execute(
                    "DELETE FROM vector_chunks WHERE wiki_entry_id = ?", (entry_id,)
                )
            await db.commit()
        await self.add(chunks)


# ─── ChromaDB Implementation (optional) ───────────────────────────────────────

class ChromaVectorIndex(VectorIndex):
    """
    Uses ChromaDB as a persistent vector store.

    Install: pip install whisper-wiki[chroma]
    """

    def __init__(self, persist_dir: str, collection_name: str = "wiki_chunks") -> None:
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "ChromaVectorIndex initialized (dir={}, collection={})",
                persist_dir, collection_name,
            )
        except ImportError:
            raise ImportError(
                "chromadb is required for ChromaVectorIndex. "
                "Install it with: pip install whisper-wiki[chroma]"
            )

    async def add(self, chunks: list[dict[str, Any]]) -> None:
        ids = [c.get("id", str(uuid.uuid4())) for c in chunks]
        embeddings = [c["embedding"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [{"wiki_entry_id": c["wiki_entry_id"]} for c in chunks]
        self._collection.add(
            ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
        )

    async def search(
        self, query_embedding: list[float], k: int = 10
    ) -> list[tuple[str, float]]:
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["metadatas", "distances"],
        )
        out: list[tuple[str, float]] = []
        if results["metadatas"] and results["distances"]:
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                entry_id = meta.get("wiki_entry_id", "")
                # Chroma returns cosine distance (0=identical, 2=opposite)
                similarity = 1.0 - dist / 2.0
                out.append((entry_id, similarity))
        return out

    async def delete(self, ids: list[str]) -> None:
        self._collection.delete(ids=ids)

    async def update(self, chunks: list[dict[str, Any]]) -> None:
        entry_ids = list({c["wiki_entry_id"] for c in chunks})
        for entry_id in entry_ids:
            existing = self._collection.get(
                where={"wiki_entry_id": entry_id}, include=[]
            )
            if existing["ids"]:
                self._collection.delete(ids=existing["ids"])
        await self.add(chunks)


# ─── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    bm25_results: list[tuple[str, float]],
    vector_results: list[tuple[str, float]],
    k: int = 60,
    alpha: float = 0.5,
) -> list[tuple[str, float]]:
    """
    Combine BM25 (keyword) and vector search results using RRF.

    RRF score: sum(1 / (k + rank)) over both result lists.
    alpha: weight given to BM25 (1-alpha for vector).

    Returns:
        List of (entry_id, rrf_score) sorted descending.
    """
    scores: dict[str, float] = {}

    for rank, (entry_id, _) in enumerate(bm25_results):
        scores[entry_id] = scores.get(entry_id, 0.0) + alpha * (1.0 / (k + rank + 1))

    for rank, (entry_id, _) in enumerate(vector_results):
        scores[entry_id] = scores.get(entry_id, 0.0) + (1 - alpha) * (1.0 / (k + rank + 1))

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def build_vector_index(db_path: str, chroma_enabled: bool, chroma_dir: str) -> VectorIndex:
    """Factory: return the appropriate VectorIndex implementation."""
    if chroma_enabled:
        try:
            return ChromaVectorIndex(persist_dir=chroma_dir)
        except ImportError:
            logger.warning("ChromaDB not available; falling back to SQLiteVectorIndex.")
    return SQLiteVectorIndex(db_path=db_path)
