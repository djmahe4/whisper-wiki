"""
Whisper transcription engine using faster-whisper.

Loads the model once at startup, then transcribes speech segments
received from the VAD processor. Runs in a thread pool executor
to avoid blocking the asyncio event loop.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncGenerator

import numpy as np
from faster_whisper import WhisperModel
from loguru import logger

from whisper_wiki.config import settings
from whisper_wiki.transcription.vad import VADProcessor


@dataclass
class TranscriptSegment:
    """A single transcribed speech segment with metadata."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    start_time: float = 0.0     # Seconds from session start
    end_time: float = 0.0
    duration_s: float = 0.0
    source: str = "mic"          # "mic" | "discord"
    speaker: str = "unknown"
    language: str = "en"
    transcription_latency_ms: float = 0.0


class WhisperEngine:
    """
    Wraps faster-whisper for async segment-based transcription.

    Usage:
        engine = WhisperEngine()
        await engine.load()
        async for segment in engine.transcribe(vad_stream):
            print(segment.text)
    """

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        self.model_size = model_size or settings.whisper_model_size
        self.device = device or settings.whisper_device
        self.compute_type = compute_type or settings.whisper_compute_type

        # Resolve "auto" device
        if self.device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"

        self._model: WhisperModel | None = None
        self._session_start = time.monotonic()

    async def load(self) -> None:
        """Load the Whisper model (blocking I/O → run in executor)."""
        logger.info(
            "Loading faster-whisper model: {} on {} ({})",
            self.model_size, self.device, self.compute_type
        )
        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            ),
        )
        logger.info("Whisper model loaded successfully.")

    async def transcribe(
        self,
        vad_stream: AsyncGenerator[np.ndarray, None],
        source: str = "mic",
        language: str | None = None,
    ) -> AsyncGenerator[TranscriptSegment, None]:
        """
        Async generator: accepts VAD segments, yields TranscriptSegment objects.

        Args:
            vad_stream: Async generator of float32 mono 16kHz speech segments.
            source: Label for the audio source ("mic", "discord").
            language: Force language code (e.g., "en"). None = auto-detect.

        Yields:
            TranscriptSegment for each transcribed segment.
        """
        if self._model is None:
            raise RuntimeError("WhisperEngine.load() must be called before transcribe()")

        loop = asyncio.get_event_loop()
        segment_start = time.monotonic()

        async for audio_array in vad_stream:
            segment_duration = len(audio_array) / 16_000
            t_before = time.monotonic()

            # Transcription is CPU/GPU-bound; run in thread pool
            try:
                result = await loop.run_in_executor(
                    None,
                    self._run_whisper,
                    audio_array,
                    language,
                )
            except Exception as exc:
                logger.error("Whisper transcription error: {}", exc)
                continue

            latency_ms = (time.monotonic() - t_before) * 1000
            now = time.monotonic()
            elapsed = now - self._session_start

            for text, detected_lang in result:
                if not text.strip():
                    continue

                seg = TranscriptSegment(
                    text=text.strip(),
                    start_time=elapsed - segment_duration,
                    end_time=elapsed,
                    duration_s=segment_duration,
                    source=source,
                    language=detected_lang,
                    transcription_latency_ms=latency_ms,
                )
                logger.info(
                    "[{}] {:.1f}ms latency | '{}...'",
                    source.upper(),
                    latency_ms,
                    seg.text[:60],
                )
                yield seg

    def _run_whisper(
        self,
        audio: np.ndarray,
        language: str | None,
    ) -> list[tuple[str, str]]:
        """
        Blocking whisper transcription (run in executor).
        Returns list of (text, language) tuples.
        """
        assert self._model is not None
        segments, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=5,
            best_of=5,
            vad_filter=False,  # VAD already done upstream
            word_timestamps=False,
        )
        detected_lang = info.language if info else "en"
        return [(seg.text, detected_lang) for seg in segments]

    async def unload(self) -> None:
        """Release the model from memory."""
        self._model = None
        logger.info("Whisper model unloaded.")
