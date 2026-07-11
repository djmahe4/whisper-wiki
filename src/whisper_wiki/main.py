"""
Main entry point for the whisper-wiki system.

Usage:
  uv run python -m whisper_wiki.main --source mic
  uv run python -m whisper_wiki.main --source discord

The application:
1. Initialises the WikiStore (creates DB tables + loads embedding model)
2. Starts the audio source
3. Runs the VAD + Whisper transcription pipeline
4. Passes each segment through the Agent Supervisor
5. Broadcasts to the HITL WebSocket
6. Serves the FastAPI dashboard on HITL_PORT
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

import uvicorn
from loguru import logger

from whisper_wiki.config import settings


def _configure_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - {message}",
        colorize=True,
    )
    if settings.log_file:
        import pathlib
        pathlib.Path(settings.log_file).parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            settings.log_file,
            level=settings.log_level,
            rotation="1 day",
            retention="30 days",
            compression="gz",
        )


async def _pipeline_loop(source_type: str) -> None:
    """Main coroutine: audio → VAD → Whisper → agents → wiki + WebSocket."""
    from whisper_wiki.audio.microphone import MicrophoneSource
    from whisper_wiki.audio.discord_source import DiscordSource
    from whisper_wiki.transcription.vad import VADProcessor
    from whisper_wiki.transcription.whisper_engine import WhisperEngine
    from whisper_wiki.agents.supervisor import AgentSupervisor
    from whisper_wiki.wiki.store import WikiStore
    from whisper_wiki.hitl.ws import enqueue_segment

    # ── Initialise shared components ─────────────────────────────────────────
    wiki_store = WikiStore()
    await wiki_store.init()

    supervisor = AgentSupervisor(wiki_store=wiki_store)

    # Store references in app state for routes (will be set when app starts)
    _APP_STATE["wiki_store"] = wiki_store
    _APP_STATE["supervisor"] = supervisor

    # ── Audio source ─────────────────────────────────────────────────────────
    if source_type == "mic":
        audio_source = MicrophoneSource(
            device_index=settings.audio_device_index
            if settings.audio_device_index >= 0
            else None
        )
        await audio_source.start()
    elif source_type == "discord":
        # Discord source is driven by bot commands; we just create it here
        discord_source = DiscordSource()
        bot = discord_source.create_bot(settings.discord_bot_token)
        asyncio.create_task(bot.start(settings.discord_bot_token))
        audio_source = discord_source
    else:
        raise ValueError(f"Unknown audio source: {source_type}")

    # ── Transcription pipeline ───────────────────────────────────────────────
    vad = VADProcessor(aggressiveness=settings.vad_aggressiveness)
    whisper = WhisperEngine()
    await whisper.load()

    logger.info("Pipeline ready. Listening on source='{}'...", source_type)

    # Chain: audio stream → VAD → Whisper → agents
    audio_stream = audio_source.stream()
    speech_stream = vad.process(audio_stream)

    async for segment in whisper.transcribe(speech_stream, source=source_type):
        # Persist raw segment
        await wiki_store.save_segment(segment)

        # Broadcast to WebSocket clients (with delay applied by broadcast worker)
        await enqueue_segment({
            "id": segment.id,
            "text": segment.text,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
            "source": segment.source,
            "language": segment.language,
            "corrected": False,
        })

        # Run agent pipeline (non-blocking: create task)
        asyncio.create_task(_run_agents(supervisor, segment, wiki_store))

    await audio_source.stop()
    await whisper.unload()


async def _run_agents(supervisor: Any, segment: Any, wiki_store: Any) -> None:
    """Run the agent pipeline for a segment (called as a background task)."""
    from whisper_wiki.hitl.ws import enqueue_segment as _enq
    try:
        result = await supervisor.process(segment)
        if result.wiki_entry_id:
            # Push a wiki-update notification to WebSocket clients
            await _enq({
                "type": "wiki_update",
                "entry_id": result.wiki_entry_id,
                "title": result.agent2.target_title if result.agent2 else "",
                "action": result.agent2.action.value if result.agent2 else "skip",
            })
    except Exception as exc:
        logger.error("Agent pipeline error for segment {}: {}", segment.id[:8], exc)


# Global state shared between pipeline and FastAPI routes
_APP_STATE: dict[str, Any] = {}


def _build_fastapi_app() -> "fastapi.FastAPI":  # type: ignore[name-defined]
    """Build FastAPI app with lazy access to shared state."""
    from whisper_wiki.hitl.app import create_app
    from whisper_wiki.hitl.ws import _broadcast_worker

    # Placeholder objects (will be replaced by actual instances once pipeline starts)
    class _LazyStore:
        def __getattr__(self, name: str):  # type: ignore[override]
            store = _APP_STATE.get("wiki_store")
            if store is None:
                raise RuntimeError("WikiStore not yet initialised")
            return getattr(store, name)

    class _LazySupervisor:
        def __getattr__(self, name: str):  # type: ignore[override]
            sup = _APP_STATE.get("supervisor")
            if sup is None:
                raise RuntimeError("Supervisor not yet initialised")
            return getattr(sup, name)

    app = create_app(_LazyStore(), _LazySupervisor())  # type: ignore[arg-type]

    @app.on_event("startup")
    async def _on_startup() -> None:
        asyncio.create_task(_broadcast_worker())
        logger.info("FastAPI dashboard started on http://{}:{}", settings.hitl_host, settings.hitl_port)

    return app


def cli() -> None:
    """CLI entry point (registered in pyproject.toml as 'whisper-wiki')."""
    parser = argparse.ArgumentParser(description="Whisper Wiki — real-time speech-to-wiki")
    parser.add_argument(
        "--source",
        choices=["mic", "discord"],
        default=settings.audio_source,
        help="Audio source (default: from AUDIO_SOURCE env var)",
    )
    args = parser.parse_args()

    _configure_logging()
    logger.info("Starting whisper-wiki (source={})", args.source)

    app = _build_fastapi_app()

    async def _main() -> None:
        pipeline_task = asyncio.create_task(_pipeline_loop(args.source))

        config = uvicorn.Config(
            app,
            host=settings.hitl_host,
            port=settings.hitl_port,
            log_level="warning",   # loguru handles app logging
        )
        server = uvicorn.Server(config)

        # Run pipeline + uvicorn concurrently
        await asyncio.gather(
            pipeline_task,
            server.serve(),
            return_exceptions=True,
        )

    asyncio.run(_main())


if __name__ == "__main__":
    cli()
