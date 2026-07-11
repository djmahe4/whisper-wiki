"""
Voice Activity Detection (VAD) wrapper using webrtcvad.

Accumulates 30 ms PCM frames and yields complete speech segments
when silence is detected. This avoids sending silence to Whisper,
reducing transcription latency and cost.
"""

from __future__ import annotations

import asyncio
import struct
from collections import deque
from typing import AsyncGenerator

import numpy as np
# webrtcvad 2.0.10 calls pkg_resources.get_distribution('webrtcvad').version
# at import time, which fails in Python 3.12 venvs without setuptools.
# Shim it using importlib.metadata.
try:
    import pkg_resources  # noqa: F401 — present in full setuptools install
except ModuleNotFoundError:
    import importlib.metadata
    import types
    import sys

    class _Dist:
        def __init__(self, name: str) -> None:
            try:
                self.version = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                self.version = "0.0.0"

    _pkg = types.ModuleType("pkg_resources")
    _pkg.get_distribution = _Dist  # type: ignore[attr-defined]
    sys.modules.setdefault("pkg_resources", _pkg)

import webrtcvad
from loguru import logger

from whisper_wiki.config import settings

# webrtcvad only accepts these frame durations
VALID_FRAME_MS = {10, 20, 30}
SAMPLE_RATE = 16_000


class VADProcessor:
    """
    Accumulates audio frames and emits complete speech segments.

    Uses a sliding window: buffer speech frames + a short padding of
    silence to avoid cutting off trailing consonants.
    """

    def __init__(
        self,
        aggressiveness: int | None = None,
        frame_duration_ms: int = 30,
        padding_duration_ms: int = 300,
        min_speech_duration_ms: int = 200,
    ) -> None:
        """
        Args:
            aggressiveness: VAD sensitivity 0–3 (3 = most aggressive silence detection).
            frame_duration_ms: Must be 10, 20, or 30 ms.
            padding_duration_ms: Silence padding before segment is emitted.
            min_speech_duration_ms: Minimum segment length to emit.
        """
        if frame_duration_ms not in VALID_FRAME_MS:
            raise ValueError(f"frame_duration_ms must be one of {VALID_FRAME_MS}")

        agg = aggressiveness if aggressiveness is not None else settings.vad_aggressiveness
        self._vad = webrtcvad.Vad(agg)
        self.frame_duration_ms = frame_duration_ms
        self.frame_samples = int(SAMPLE_RATE * frame_duration_ms / 1000)
        self.padding_frames = int(padding_duration_ms / frame_duration_ms)
        self.min_speech_frames = int(min_speech_duration_ms / frame_duration_ms)

        # Ring buffer tracks recent speech/silence decisions
        self._ring: deque[bool] = deque(maxlen=self.padding_frames)
        self._speech_buffer: list[np.ndarray] = []
        self._in_speech = False

        logger.debug(
            "VAD initialized: aggressiveness={} frame={}ms padding={}ms min_speech={}ms",
            agg, frame_duration_ms, padding_duration_ms, min_speech_duration_ms,
        )

    def _is_speech(self, frame: np.ndarray) -> bool:
        """Convert float32 frame to int16 bytes and query webrtcvad."""
        pcm_int16 = (frame * 32767).astype(np.int16)
        pcm_bytes = pcm_int16.tobytes()
        try:
            return self._vad.is_speech(pcm_bytes, SAMPLE_RATE)
        except Exception as exc:
            logger.warning("VAD error: {}; treating as silence", exc)
            return False

    def _ensure_frame_size(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Split an arbitrary-length chunk into exact frame_samples pieces."""
        frames: list[np.ndarray] = []
        pos = 0
        while pos + self.frame_samples <= len(chunk):
            frames.append(chunk[pos : pos + self.frame_samples])
            pos += self.frame_samples
        return frames

    async def process(
        self, audio_stream: AsyncGenerator[np.ndarray, None]
    ) -> AsyncGenerator[np.ndarray, None]:
        """
        Async generator: accepts audio chunks, yields complete speech segments.

        Args:
            audio_stream: async generator of float32 mono chunks (any size).

        Yields:
            float32 numpy arrays representing complete speech segments.
        """
        overflow: np.ndarray = np.empty(0, dtype=np.float32)

        async for chunk in audio_stream:
            # Prepend any leftover samples from the previous chunk
            if len(overflow):
                chunk = np.concatenate([overflow, chunk])

            frames = self._ensure_frame_size(chunk)
            # Store remainder for next iteration
            used_samples = len(frames) * self.frame_samples
            overflow = chunk[used_samples:].copy()

            for frame in frames:
                result = await asyncio.get_event_loop().run_in_executor(
                    None, self._is_speech, frame
                )

                if result:
                    if not self._in_speech:
                        logger.debug("VAD: speech start detected")
                        self._in_speech = True
                    self._speech_buffer.append(frame)
                    self._ring.append(True)
                else:
                    self._ring.append(False)
                    if self._in_speech:
                        self._speech_buffer.append(frame)  # include trailing silence frame

                    # Emit if: was in speech AND recent ring is all silence
                    if self._in_speech and not any(self._ring):
                        segment = np.concatenate(self._speech_buffer)
                        self._speech_buffer = []
                        self._in_speech = False

                        # Calculate length of actual speech (excluding the trailing silence padding)
                        actual_speech_len = len(segment) - (self.padding_frames * self.frame_samples)
                        if actual_speech_len >= self.min_speech_frames * self.frame_samples:
                            duration_s = len(segment) / SAMPLE_RATE
                            logger.info("VAD: emitting segment {:.2f}s", duration_s)
                            yield segment
                        else:
                            logger.debug("VAD: segment too short, discarding")
