"""
WikiStore — async CRUD for wiki entries and transcript segments.

Source of truth: SQLite with FTS5 full-text search.
Optional acceleration: ChromaDB via VectorIndex interface.
Retrieval: Hybrid BM25 (FTS5) + vector search with RRF fusion.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import aiosqlite
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from whisper_wiki.config import settings
from whisper_wiki.transcription.whisper_engine import TranscriptSegment
from whisper_wiki.wiki.models import WikiEntry, TranscriptSegmentModel
from whisper_wiki.wiki.vector_index import VectorIndex, build_vector_index, reciprocal_rank_fusion

# DDL for tables + FTS5 virtual table
_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS wiki_entries (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    content       TEXT NOT NULL DEFAULT '',
    category      TEXT NOT NULL DEFAULT 'general',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    source_segments TEXT NOT NULL DEFAULT '[]',
    related_titles  TEXT NOT NULL DEFAULT '[]',
    version       INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id            TEXT PRIMARY KEY,
    text          TEXT NOT NULL DEFAULT '',
    start_time    REAL NOT NULL DEFAULT 0.0,
    end_time      REAL NOT NULL DEFAULT 0.0,
    duration_s    REAL NOT NULL DEFAULT 0.0,
    source        TEXT NOT NULL DEFAULT 'mic',
    speaker       TEXT NOT NULL DEFAULT 'unknown',
    language      TEXT NOT NULL DEFAULT 'en',
    wiki_entry_id TEXT REFERENCES wiki_entries(id),
    is_corrected  INTEGER NOT NULL DEFAULT 0,
    corrected_text TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_chunks (
    id            TEXT PRIMARY KEY,
    wiki_entry_id TEXT NOT NULL REFERENCES wiki_entries(id) ON DELETE CASCADE,
    chunk_text    TEXT NOT NULL DEFAULT '',
    embedding     TEXT NOT NULL DEFAULT '[]',
    chunk_index   INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- FTS5 virtual table for BM25 keyword search
CREATE VIRTUAL TABLE IF NOT EXISTS wiki_fts USING fts5(
    title,
    content,
    content='wiki_entries',
    content_rowid='rowid',
    tokenize='porter ascii'
);

-- Keep FTS5 in sync with wiki_entries
CREATE TRIGGER IF NOT EXISTS wiki_entries_ai AFTER INSERT ON wiki_entries BEGIN
    INSERT INTO wiki_fts(rowid, title, content) VALUES (new.rowid, new.title, new.content);
END;
CREATE TRIGGER IF NOT EXISTS wiki_entries_au AFTER UPDATE ON wiki_entries BEGIN
    INSERT INTO wiki_fts(wiki_fts, rowid, title, content) VALUES ('delete', old.rowid, old.title, old.content);
    INSERT INTO wiki_fts(rowid, title, content) VALUES (new.rowid, new.title, new.content);
END;
CREATE TRIGGER IF NOT EXISTS wiki_entries_ad AFTER DELETE ON wiki_entries BEGIN
    INSERT INTO wiki_fts(wiki_fts, rowid, title, content) VALUES ('delete', old.rowid, old.title, old.content);
END;
"""


def _escape_fts5(query: str) -> str:
    """Escape special FTS5 characters to prevent query syntax errors."""
    return '"' + query.replace('"', '""') + '"'


class WikiStore:
    """Async wiki knowledge base backed by SQLite + FTS5 + VectorIndex."""

    CHUNK_SIZE = 512   # characters per embedding chunk
    CHUNK_OVERLAP = 64

    def __init__(self) -> None:
        self._db_path = settings.wiki_db_path
        self._vector_index: VectorIndex = build_vector_index(
            db_path=self._db_path,
            chroma_enabled=settings.chroma_enabled,
            chroma_dir=settings.chroma_persist_dir,
        )
        self._embedder: SentenceTransformer | None = None
        logger.info("WikiStore using db={} chroma={}", self._db_path, settings.chroma_enabled)

    async def init(self) -> None:
        """Create tables and load the embedding model."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.executescript(_SCHEMA_SQL)
            await db.commit()
        logger.info("WikiStore: database schema ready.")

        # Load sentence-transformer in thread pool (blocking I/O)
        import asyncio
        loop = asyncio.get_event_loop()
        self._embedder = await loop.run_in_executor(
            None,
            lambda: SentenceTransformer(settings.embedding_model),
        )
        logger.info("Embedding model '{}' loaded.", settings.embedding_model)

    # ─── Write Operations ────────────────────────────────────────────────────

    async def upsert(
        self,
        title: str,
        content: str,
        category: str = "general",
        source_segment_ids: list[str] | None = None,
        related_titles: list[str] | None = None,
    ) -> str:
        """
        Create a new wiki entry or update an existing one by title.

        Returns the entry ID.
        """
        now = datetime.now(timezone.utc).isoformat()
        source_segment_ids = source_segment_ids or []
        related_titles = related_titles or []

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row

            # Check if title exists
            async with db.execute(
                "SELECT id, source_segments, version FROM wiki_entries WHERE title = ?",
                (title,),
            ) as cursor:
                row = await cursor.fetchone()

            if row:
                # Merge source segments
                existing_segs: list[str] = json.loads(row["source_segments"])
                merged_segs = list(set(existing_segs + source_segment_ids))

                await db.execute(
                    """
                    UPDATE wiki_entries SET
                        content = ?,
                        category = ?,
                        updated_at = ?,
                        source_segments = ?,
                        related_titles = ?,
                        version = version + 1
                    WHERE id = ?
                    """,
                    (
                        content,
                        category,
                        now,
                        json.dumps(merged_segs),
                        json.dumps(related_titles),
                        row["id"],
                    ),
                )
                entry_id = row["id"]
                action = "UPDATED"
            else:
                entry_id = str(uuid.uuid4())
                await db.execute(
                    """
                    INSERT INTO wiki_entries
                        (id, title, content, category, created_at, updated_at,
                         source_segments, related_titles, version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        entry_id, title, content, category, now, now,
                        json.dumps(source_segment_ids),
                        json.dumps(related_titles),
                    ),
                )
                action = "CREATED"

            await db.commit()

        logger.debug("WikiStore {}: '{}' (id={})", action, title[:40], entry_id[:8])

        # Update vector index asynchronously
        await self._index_entry(entry_id, title, content)

        return entry_id

    async def _index_entry(self, entry_id: str, title: str, content: str) -> None:
        """Chunk the wiki content and update the vector index."""
        if self._embedder is None:
            return

        import asyncio
        text = f"{title}\n\n{content}"
        chunks = self._chunk_text(text)

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self._embedder.encode(chunks, normalize_embeddings=True).tolist(),
        )

        chunk_docs = [
            {
                "id": str(uuid.uuid4()),
                "wiki_entry_id": entry_id,
                "text": chunk,
                "embedding": emb,
                "chunk_index": i,
            }
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        await self._vector_index.update(chunk_docs)

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks for embedding."""
        chunks: list[str] = []
        step = self.CHUNK_SIZE - self.CHUNK_OVERLAP
        for i in range(0, len(text), step):
            chunk = text[i : i + self.CHUNK_SIZE]
            if chunk.strip():
                chunks.append(chunk)
            if i + self.CHUNK_SIZE >= len(text):
                break
        return chunks or [text[:self.CHUNK_SIZE]]

    async def save_segment(self, segment: TranscriptSegment, wiki_entry_id: str | None = None) -> None:
        """Persist a transcript segment to the database."""
        now = datetime.now(timezone.utc).isoformat()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR IGNORE INTO transcript_segments
                    (id, text, start_time, end_time, duration_s, source, speaker,
                     language, wiki_entry_id, is_corrected, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    segment.id, segment.text, segment.start_time, segment.end_time,
                    segment.duration_s, segment.source, segment.speaker,
                    segment.language, wiki_entry_id, now,
                ),
            )
            await db.commit()

    async def apply_correction(self, segment_id: str, corrected_text: str) -> None:
        """Apply a HITL correction to a transcript segment."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                UPDATE transcript_segments
                SET is_corrected = 1, corrected_text = ?
                WHERE id = ?
                """,
                (corrected_text, segment_id),
            )
            await db.commit()
        logger.info("Correction applied to segment {}", segment_id[:8])

    # ─── Read Operations ─────────────────────────────────────────────────────

    async def list_titles(self) -> list[str]:
        """Return all wiki entry titles (for Agent 2 context)."""
        async with aiosqlite.connect(self._db_path) as db:
            async with db.execute("SELECT title FROM wiki_entries ORDER BY updated_at DESC") as cur:
                rows = await cur.fetchall()
        return [r[0] for r in rows]

    async def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        """Fetch a wiki entry by ID."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM wiki_entries WHERE id = ?", (entry_id,)
            ) as cur:
                row = await cur.fetchone()
        return dict(row) if row else None

    async def list_entries(
        self, category: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """List wiki entries with optional category filter."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if category:
                async with db.execute(
                    "SELECT * FROM wiki_entries WHERE category = ? ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                    (category, limit, offset),
                ) as cur:
                    rows = await cur.fetchall()
            else:
                async with db.execute(
                    "SELECT * FROM wiki_entries ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ) as cur:
                    rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        """
        Hybrid search: BM25 (FTS5) + vector + RRF fusion.

        Args:
            query: Natural language search query.
            k: Maximum results to return.

        Returns:
            List of wiki entry dicts sorted by RRF score.
        """
        # ── BM25 via FTS5 ────────────────────────────────────────────────
        bm25_results: list[tuple[str, float]] = []
        escaped = _escape_fts5(query)
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            try:
                async with db.execute(
                    """
                    SELECT we.id, rank
                    FROM wiki_fts
                    JOIN wiki_entries we ON wiki_fts.rowid = we.rowid
                    WHERE wiki_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (escaped, k * 2),
                ) as cur:
                    rows = await cur.fetchall()
                bm25_results = [(r["id"], float(-r["rank"])) for r in rows]
            except Exception as exc:
                logger.warning("FTS5 search error: {}", exc)

        # ── Vector search ────────────────────────────────────────────────
        vector_results: list[tuple[str, float]] = []
        if self._embedder:
            import asyncio
            loop = asyncio.get_event_loop()
            q_emb = await loop.run_in_executor(
                None,
                lambda: self._embedder.encode([query], normalize_embeddings=True)[0].tolist(),
            )
            vector_results = await self._vector_index.search(q_emb, k=k * 2)

        # ── RRF fusion ───────────────────────────────────────────────────
        fused = reciprocal_rank_fusion(bm25_results, vector_results, k=60)
        top_ids = [entry_id for entry_id, _ in fused[:k]]

        # Fetch full entries
        if not top_ids:
            return []
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            placeholders = ",".join("?" * len(top_ids))
            async with db.execute(
                f"SELECT * FROM wiki_entries WHERE id IN ({placeholders})",
                top_ids,
            ) as cur:
                rows = await cur.fetchall()
        entry_map = {r["id"]: dict(r) for r in rows}
        return [entry_map[eid] for eid in top_ids if eid in entry_map]

    async def list_segments(
        self, limit: int = 100, offset: int = 0, uncorrected_only: bool = False
    ) -> list[dict[str, Any]]:
        """List transcript segments, optionally filtering to uncorrected ones."""
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            if uncorrected_only:
                async with db.execute(
                    "SELECT * FROM transcript_segments WHERE is_corrected = 0 ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ) as cur:
                    rows = await cur.fetchall()
            else:
                async with db.execute(
                    "SELECT * FROM transcript_segments ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ) as cur:
                    rows = await cur.fetchall()
        return [dict(r) for r in rows]
