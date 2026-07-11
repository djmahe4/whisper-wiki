"""Tests for the VAD processor."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest


def make_speech_chunk(samples: int = 480, amplitude: float = 0.3) -> np.ndarray:
    """Generate a sine wave chunk (mimics speech)."""
    t = np.linspace(0, samples / 16000, samples)
    return (np.sin(2 * np.pi * 300 * t) * amplitude).astype(np.float32)


def make_silence_chunk(samples: int = 480) -> np.ndarray:
    return np.zeros(samples, dtype=np.float32)


async def fake_stream(chunks: list[np.ndarray]):
    for chunk in chunks:
        yield chunk
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_vad_emits_speech_segment():
    from whisper_wiki.transcription.vad import VADProcessor
    vad = VADProcessor(aggressiveness=0, min_speech_duration_ms=60)

    # 1 second of speech + 0.5s silence (enough to trigger segment end)
    speech = [make_speech_chunk(480) for _ in range(34)]  # ~1s at 30ms frames
    silence = [make_silence_chunk(480) for _ in range(20)]  # ~0.6s silence
    chunks = speech + silence

    segments = []
    async for seg in vad.process(fake_stream(chunks)):
        segments.append(seg)

    # At least one segment should be emitted
    assert len(segments) >= 1
    assert all(isinstance(s, np.ndarray) for s in segments)


@pytest.mark.asyncio
async def test_vad_drops_short_segments():
    from whisper_wiki.transcription.vad import VADProcessor
    vad = VADProcessor(aggressiveness=0, min_speech_duration_ms=500)

    # Very short speech (< min_speech_duration)
    short_speech = [make_speech_chunk(480) for _ in range(3)]  # ~90ms
    silence = [make_silence_chunk(480) for _ in range(20)]
    chunks = short_speech + silence

    segments = []
    async for seg in vad.process(fake_stream(chunks)):
        segments.append(seg)

    # With 500ms minimum, a 90ms segment should be dropped
    assert len(segments) == 0
