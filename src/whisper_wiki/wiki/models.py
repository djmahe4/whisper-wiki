"""
SQLite database models using SQLModel + aiosqlite.

Schema:
  wiki_entries       — main knowledge base, FTS5-indexed for keyword search
  transcript_segments — raw transcription log with HITL correction support
  vector_chunks      — embedding chunks for SQLite vector fallback
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel


class WikiEntry(SQLModel, table=True):
    """A wiki article created or updated by Agent 2."""

    __tablename__ = "wiki_entries"

    id: str = Field(primary_key=True)
    title: str = Field(index=True)
    content: str = Field(default="")
    category: str = Field(default="general")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    source_segments: str = Field(default="[]")   # JSON list of segment IDs
    related_titles: str = Field(default="[]")    # JSON list of related entry titles
    version: int = Field(default=1)

    @property
    def source_segment_ids(self) -> list[str]:
        return json.loads(self.source_segments)

    @property
    def related_title_list(self) -> list[str]:
        return json.loads(self.related_titles)


class TranscriptSegmentModel(SQLModel, table=True):
    """A single transcribed speech segment with optional HITL correction."""

    __tablename__ = "transcript_segments"

    id: str = Field(primary_key=True)
    text: str = Field(default="")
    start_time: float = Field(default=0.0)
    end_time: float = Field(default=0.0)
    duration_s: float = Field(default=0.0)
    source: str = Field(default="mic")
    speaker: str = Field(default="unknown")
    language: str = Field(default="en")
    wiki_entry_id: Optional[str] = Field(default=None, foreign_key="wiki_entries.id")
    is_corrected: bool = Field(default=False)
    corrected_text: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class VectorChunk(SQLModel, table=True):
    """
    An embedding chunk stored as a JSON float array in SQLite.
    Used as the default vector store when ChromaDB is disabled.
    """

    __tablename__ = "vector_chunks"

    id: str = Field(primary_key=True)
    wiki_entry_id: str = Field(foreign_key="wiki_entries.id", index=True)
    chunk_text: str = Field(default="")
    embedding: str = Field(default="[]")    # JSON list of floats
    chunk_index: int = Field(default=0)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @property
    def embedding_vector(self) -> list[float]:
        return json.loads(self.embedding)
