"""
Microphone audio source using sounddevice.

Captures stereo (or mono) input and mixes down to mono 16 kHz float32
compatible with faster-whisper.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import sounddevice as sd
from loguru import logger

from whisper_wiki.audio.base import AudioSource
from whisper_wiki.config import settings


class MicrophoneSource(AudioSource):
    """Captures audio from the system microphone via sounddevice."""

    def __init__(
        self,
        device_index: int | None = None,
        chunk_duration_ms: int = 30,
    ) -> None:
        """
        Args:
            device_index: sounddevice device index. None = system default.
            chunk_duration_ms: Chunk size in ms (30ms recommended for VAD).
        """
        super().__init__(chunk_duration_ms=chunk_duration_ms)
        self.device_index = (
            device_index
            if device_index is not None and device_index >= 0
            else None
        )
        self._stream: sd.InputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        await super().start()
        self._loop = asyncio.get_event_loop()

        # Detect number of input channels on the chosen device
        try:
            device_info: dict[str, Any] = sd.query_devices(
                self.device_index, kind="input"
            )
            channels = min(int(device_info["max_input_channels"]), 2)  # cap at stereo
        except Exception:
            channels = 1  # fall back to mono

        logger.info(
            "Starting microphone capture: device={} channels={} sample_rate={}Hz chunk={}ms",
            self.device_index or "default",
            channels,
            self.SAMPLE_RATE,
            self.chunk_duration_ms,
        )

        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            blocksize=self.chunk_samples,
            device=self.device_index,
            channels=channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        logger.info("Microphone stream started.")

    async def stop(self) -> None:
        await super().stop()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            logger.info("Microphone stream stopped.")

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        """Called by sounddevice in a background thread for each audio block."""
        if status:
            logger.warning("sounddevice status: {}", status)

        # Mix stereo → mono (average channels)
        if indata.ndim > 1 and indata.shape[1] > 1:
            mono = np.mean(indata, axis=1)
        else:
            mono = indata.flatten()

        # Thread-safe push to asyncio queue
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._async_put(mono.copy()), self._loop
            )

    async def _async_put(self, chunk: np.ndarray) -> None:
        self._put_audio(chunk)

    @staticmethod
    def list_devices() -> None:
        """Print available audio input devices."""
        print(sd.query_devices())


if __name__ == "__main__":
    import asyncio

    async def demo() -> None:
        MicrophoneSource.list_devices()
        src = MicrophoneSource(
            device_index=settings.audio_device_index
            if settings.audio_device_index >= 0
            else None
        )
        await src.start()
        print("Recording 3 seconds of audio...")
        collected: list[np.ndarray] = []
        async for chunk in src.stream():
            collected.append(chunk)
            if len(collected) * src.chunk_duration_ms >= 3000:
                break
        await src.stop()
        audio = np.concatenate(collected)
        print(f"Captured {len(audio)} samples ({len(audio)/src.SAMPLE_RATE:.1f}s)")

    asyncio.run(demo())
