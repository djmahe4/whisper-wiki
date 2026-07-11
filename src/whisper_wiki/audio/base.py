"""
Abstract base class for all audio sources.

Every audio source must yield numpy float32 mono arrays at 16 kHz
so the Whisper engine receives a consistent format regardless of origin.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import AsyncGenerator

import numpy as np


class AudioSource(ABC):
    """Abstract audio source that streams 16 kHz mono PCM frames."""

    SAMPLE_RATE: int = 16_000  # Whisper requirement

    def __init__(self, chunk_duration_ms: int = 30) -> None:
        """
        Args:
            chunk_duration_ms: Duration of each audio chunk in milliseconds.
                               30 ms is the standard for webrtcvad.
        """
        self.chunk_duration_ms = chunk_duration_ms
        self.chunk_samples = int(self.SAMPLE_RATE * chunk_duration_ms / 1000)
        self._running = False
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=500)

    @abstractmethod
    async def start(self) -> None:
        """Initialize and begin capturing audio. Must call super().start()."""
        self._running = True

    @abstractmethod
    async def stop(self) -> None:
        """Stop capturing audio. Must call super().stop()."""
        self._running = False

    async def stream(self) -> AsyncGenerator[np.ndarray, None]:
        """
        Yield audio chunks as float32 numpy arrays.
        Each chunk is exactly `chunk_samples` samples at 16 kHz mono.
        """
        while self._running:
            try:
                chunk = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield chunk
            except asyncio.TimeoutError:
                continue

    def _put_audio(self, mono_float32: np.ndarray) -> None:
        """
        Push a mono float32 array onto the queue (non-blocking).
        Drops oldest chunk if queue is full to prevent unbounded memory growth.
        """
        try:
            self._queue.put_nowait(mono_float32.astype(np.float32))
        except asyncio.QueueFull:
            try:
                self._queue.get_nowait()  # discard oldest
                self._queue.put_nowait(mono_float32.astype(np.float32))
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass  # race condition; skip this chunk

    @property
    def is_running(self) -> bool:
        return self._running
