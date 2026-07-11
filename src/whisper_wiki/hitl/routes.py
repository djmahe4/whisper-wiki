"""
REST API routes for the HITL dashboard.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter()


def _store(request: Request):  # type: ignore[return]
    return request.app.state.wiki_store


def _supervisor(request: Request):  # type: ignore[return]
    return request.app.state.supervisor


# ─── Wiki Endpoints ───────────────────────────────────────────────────────────

@router.get("/wiki", response_model=list[dict[str, Any]])
async def list_wiki(
    request: Request,
    category: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List wiki entries with optional category filter."""
    return await _store(request).list_entries(category=category, limit=limit, offset=offset)


@router.get("/wiki/{entry_id}", response_model=dict[str, Any])
async def get_wiki_entry(request: Request, entry_id: str) -> dict[str, Any]:
    """Fetch a single wiki entry by ID."""
    entry = await _store(request).get_entry(entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Wiki entry not found")
    return entry


@router.get("/search", response_model=list[dict[str, Any]])
async def search_wiki(
    request: Request, q: str, k: int = 10
) -> list[dict[str, Any]]:
    """Hybrid BM25 + vector search across wiki entries."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return await _store(request).search(q, k=k)


# ─── Transcript Segments ──────────────────────────────────────────────────────

@router.get("/segments", response_model=list[dict[str, Any]])
async def list_segments(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    uncorrected_only: bool = False,
) -> list[dict[str, Any]]:
    """List transcript segments, optionally filtered to uncorrected ones."""
    return await _store(request).list_segments(
        limit=limit, offset=offset, uncorrected_only=uncorrected_only
    )


# ─── HITL Correction ─────────────────────────────────────────────────────────

class CorrectionRequest(BaseModel):
    segment_id: str
    corrected_text: str


@router.post("/correct", status_code=200)
async def submit_correction(
    request: Request, body: CorrectionRequest
) -> dict[str, str]:
    """Submit a human correction for a transcript segment."""
    if not body.corrected_text.strip():
        raise HTTPException(status_code=400, detail="corrected_text cannot be empty")
    await _store(request).apply_correction(body.segment_id, body.corrected_text)
    return {"status": "ok", "segment_id": body.segment_id}


# ─── Metrics ─────────────────────────────────────────────────────────────────

@router.get("/metrics", response_model=dict[str, Any])
async def get_metrics(request: Request) -> dict[str, Any]:
    """Return pipeline latency and rate limiter status."""
    return _supervisor(request).get_metrics()
