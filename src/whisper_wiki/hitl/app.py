"""
FastAPI application factory for the HITL dashboard.

Routes:
  GET  /              → static HTML dashboard
  GET  /api/wiki      → list wiki entries
  GET  /api/wiki/{id} → single wiki entry
  GET  /api/segments  → recent transcript segments
  POST /api/correct   → submit a HITL correction
  GET  /api/search    → hybrid search
  GET  /api/metrics   → pipeline metrics
  WS   /ws/live       → live subtitle WebSocket feed

Static files served from hitl/static/
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from whisper_wiki.hitl.routes import router as api_router
from whisper_wiki.hitl.ws import router as ws_router

_STATIC_DIR = Path(__file__).parent / "static"


def create_app(wiki_store: "WikiStore", supervisor: "AgentSupervisor") -> FastAPI:  # type: ignore[name-defined]
    """
    Build and configure the FastAPI application.

    Args:
        wiki_store: Shared WikiStore instance.
        supervisor: Shared AgentSupervisor instance.

    Returns:
        Configured FastAPI application.
    """
    from whisper_wiki.wiki.store import WikiStore
    from whisper_wiki.agents.supervisor import AgentSupervisor

    app = FastAPI(
        title="Whisper Wiki",
        description="Real-time speech-to-wiki HITL dashboard",
        version="0.1.0",
    )

    # Attach shared state so routes can access them
    app.state.wiki_store = wiki_store
    app.state.supervisor = supervisor

    # REST API routes
    app.include_router(api_router, prefix="/api")

    # WebSocket live feed
    app.include_router(ws_router)

    # Static files (dashboard HTML)
    if _STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")

    return app
