"""
WebSocket manager for live subtitle feed with configurable delay offset.

Clients connect to /ws/live and receive TranscriptSegment JSON messages
delayed by HITL_DELAY_OFFSET seconds to allow human correction.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

from whisper_wiki.config import settings

router = APIRouter()


class ConnectionManager:
    """Manages all active WebSocket connections."""

    def __init__(self) -> None:
        self._active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._active.append(ws)
        logger.info("WS client connected (total={})", len(self._active))

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._active:
            self._active.remove(ws)
        logger.info("WS client disconnected (total={})", len(self._active))

    async def broadcast(self, message: str) -> None:
        """Broadcast a JSON string to all connected clients."""
        dead: list[WebSocket] = []
        for ws in list(self._active):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    @property
    def connection_count(self) -> int:
        return len(self._active)


# Singleton connection manager (shared across the app lifetime)
manager = ConnectionManager()

# Internal queue: segments are pushed here by the pipeline, then broadcast with delay
_segment_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)


async def enqueue_segment(segment_data: dict[str, Any]) -> None:
    """
    Called by the pipeline to publish a new segment.
    The segment will be broadcast after HITL_DELAY_OFFSET seconds.
    """
    try:
        _segment_queue.put_nowait(segment_data)
    except asyncio.QueueFull:
        logger.warning("WS segment queue full — dropping oldest segment")
        try:
            _segment_queue.get_nowait()
            _segment_queue.put_nowait(segment_data)
        except (asyncio.QueueEmpty, asyncio.QueueFull):
            pass


async def _broadcast_worker() -> None:
    """
    Background task that:
    1. Dequeues a segment
    2. Waits HITL_DELAY_OFFSET seconds
    3. Broadcasts to all WS clients
    """
    logger.info(
        "WS broadcast worker started (delay={}s)", settings.hitl_delay_offset
    )
    while True:
        segment_data = await _segment_queue.get()
        if settings.hitl_delay_offset > 0:
            await asyncio.sleep(settings.hitl_delay_offset)
        payload = json.dumps(segment_data)
        await manager.broadcast(payload)
        _segment_queue.task_done()


@router.websocket("/ws/live")
async def live_feed(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for live subtitle display.

    Each message is a JSON object:
    {
      "id": "...",
      "text": "transcribed text",
      "start_time": 123.45,
      "end_time": 127.89,
      "source": "mic",
      "language": "en",
      "corrected": false
    }
    """
    await manager.connect(websocket)
    try:
        # Keep connection open; data is pushed from _broadcast_worker
        await websocket.send_json({"type": "connected", "delay_offset": settings.hitl_delay_offset})
        while True:
            # Just wait; client can send pings or corrections
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Echo back acknowledgement
                await websocket.send_json({"type": "ack", "received": msg[:100]})
            except asyncio.TimeoutError:
                # Send keepalive ping
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        manager.disconnect(websocket)
