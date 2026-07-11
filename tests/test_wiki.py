"""Tests for the wiki store (in-memory SQLite)."""

from __future__ import annotations

import pytest

from whisper_wiki.wiki.store import WikiStore
from whisper_wiki.wiki.vector_index import reciprocal_rank_fusion


@pytest.fixture
async def store(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("CHROMA_ENABLED", "false")
    monkeypatch.setenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    from whisper_wiki.config import Settings
    from unittest.mock import patch
    with patch("whisper_wiki.wiki.store.settings", Settings(
        wiki_db_path=str(tmp_path / "test.db"),
        chroma_enabled=False,
        embedding_model="all-MiniLM-L6-v2",
    )):
        s = WikiStore()
        await s.init()
        yield s


@pytest.mark.asyncio
async def test_upsert_creates_entry(store):
    entry_id = await store.upsert(
        title="Python",
        content="Python is a programming language.",
        category="technology",
    )
    assert entry_id

    titles = await store.list_titles()
    assert "Python" in titles


@pytest.mark.asyncio
async def test_upsert_updates_existing(store):
    id1 = await store.upsert(title="Rust", content="Rust v1", category="technology")
    id2 = await store.upsert(title="Rust", content="Rust v2 — updated", category="technology")
    assert id1 == id2  # Same entry updated

    entry = await store.get_entry(id1)
    assert entry is not None
    assert "v2" in entry["content"]
    assert entry["version"] == 2


@pytest.mark.asyncio
async def test_list_entries(store):
    await store.upsert("Entry A", "Content A", category="technology")
    await store.upsert("Entry B", "Content B", category="concept")

    all_entries = await store.list_entries()
    assert len(all_entries) == 2

    tech_entries = await store.list_entries(category="technology")
    assert len(tech_entries) == 1
    assert tech_entries[0]["title"] == "Entry A"


@pytest.mark.asyncio
async def test_apply_correction(store, tmp_path):
    from whisper_wiki.transcription.whisper_engine import TranscriptSegment
    seg = TranscriptSegment(text="helo world", source="mic")
    await store.save_segment(seg)
    await store.apply_correction(seg.id, "hello world")

    segs = await store.list_segments()
    corrected = next((s for s in segs if s["id"] == seg.id), None)
    assert corrected is not None
    assert corrected["is_corrected"] == 1
    assert corrected["corrected_text"] == "hello world"


def test_rrf_fusion_combines_results():
    bm25 = [("entry_a", 10.0), ("entry_b", 8.0), ("entry_c", 5.0)]
    vector = [("entry_b", 0.95), ("entry_a", 0.88), ("entry_d", 0.70)]

    fused = reciprocal_rank_fusion(bm25, vector, k=60, alpha=0.5)
    ids = [e for e, _ in fused]

    # Both entry_a and entry_b appear in both lists — should be at top
    assert ids[0] in ("entry_a", "entry_b")
    assert ids[1] in ("entry_a", "entry_b")
    # entry_d only in vector, entry_c only in BM25
    assert "entry_d" in ids
    assert "entry_c" in ids


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([("a", 1.0)], []) == [("a", pytest.approx(0.5 / 61, rel=0.01))]
