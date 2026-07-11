"""
Discord audio source using py-cord.

Intercepts raw Opus packets from a Discord voice channel,
decodes them to PCM at 16 kHz mono float32, and feeds the
shared audio queue for Whisper transcription.

Bot commands:
  !join  — join the caller's voice channel and start transcription
  !leave — leave the voice channel
  !wiki  — post the latest wiki summary in the text channel
"""

from __future__ import annotations

import asyncio
import io
import struct
from typing import TYPE_CHECKING

import discord
import numpy as np
from discord.ext import commands
from loguru import logger

from whisper_wiki.audio.base import AudioSource

if TYPE_CHECKING:
    pass

try:
    import opuslib
    OPUS_AVAILABLE = True
except ImportError:
    OPUS_AVAILABLE = False
    logger.warning("opuslib not installed; Discord Opus decode will use discord.py native decoder")


class DiscordAudioSink(discord.AudioSink):
    """
    py-cord AudioSink that forwards decoded PCM to the shared queue.

    py-cord calls `write(user, data)` with AudioData objects containing
    48 kHz stereo PCM. We resample to 16 kHz mono for Whisper.
    """

    def __init__(self, source: "DiscordSource") -> None:
        self._source = source

    def write(self, user: discord.User | None, data: discord.AudioData) -> None:
        """Receive 48 kHz stereo PCM from discord, convert to 16 kHz mono."""
        try:
            # data.pcm is raw int16 bytes, 48 kHz stereo (2 ch × 2 bytes)
            pcm_bytes = data.pcm
            samples_48k = np.frombuffer(pcm_bytes, dtype=np.int16).reshape(-1, 2)

            # Mix stereo → mono
            mono_48k = samples_48k.mean(axis=1).astype(np.float32) / 32768.0

            # Downsample 48 kHz → 16 kHz (factor of 3)
            mono_16k = mono_48k[::3]

            self._source._put_audio(mono_16k)
        except Exception as exc:
            logger.error("DiscordAudioSink.write error: {}", exc)

    def cleanup(self) -> None:
        logger.debug("DiscordAudioSink cleanup called.")


class DiscordSource(AudioSource):
    """
    Discord voice channel audio source.

    Provides a py-cord bot with !join / !leave / !wiki commands.
    Decoded audio is streamed as 16 kHz mono float32.
    """

    def __init__(self, chunk_duration_ms: int = 30) -> None:
        super().__init__(chunk_duration_ms=chunk_duration_ms)
        self.bot: commands.Bot | None = None
        self._voice_client: discord.VoiceClient | None = None

    def create_bot(self, token: str) -> commands.Bot:
        """Create and configure the Discord bot instance."""
        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True

        bot = commands.Bot(command_prefix="!", intents=intents)
        self.bot = bot
        self._register_commands(bot)
        return bot

    def _register_commands(self, bot: commands.Bot) -> None:
        """Register !join, !leave, !wiki commands."""

        source_ref = self

        @bot.command(name="join")
        async def join(ctx: commands.Context) -> None:
            """Join the caller's voice channel."""
            if not ctx.author.voice or not ctx.author.voice.channel:
                await ctx.send("❌ You must be in a voice channel.")
                return

            channel = ctx.author.voice.channel
            if source_ref._voice_client and source_ref._voice_client.is_connected():
                await source_ref._voice_client.move_to(channel)
            else:
                source_ref._voice_client = await channel.connect()

            sink = DiscordAudioSink(source_ref)
            source_ref._voice_client.start_recording(
                sink,
                _recording_finished,
                ctx,
            )
            source_ref._running = True
            await ctx.send(f"🎙️ Listening in **{channel.name}** — transcribing to wiki...")
            logger.info("Discord: joined voice channel '{}'", channel.name)

        @bot.command(name="leave")
        async def leave(ctx: commands.Context) -> None:
            """Leave the voice channel."""
            if source_ref._voice_client and source_ref._voice_client.is_connected():
                source_ref._voice_client.stop_recording()
                await source_ref._voice_client.disconnect()
                source_ref._running = False
                await ctx.send("👋 Left the voice channel.")
                logger.info("Discord: left voice channel.")
            else:
                await ctx.send("❌ Not in a voice channel.")

        @bot.command(name="wiki")
        async def wiki(ctx: commands.Context) -> None:
            """Post a brief wiki summary (placeholder — wired up by supervisor)."""
            await ctx.send("📖 Wiki is being built... check the dashboard at http://localhost:8000")

        async def _recording_finished(sink: DiscordAudioSink, ctx: commands.Context) -> None:
            logger.debug("Discord recording sink finished.")

    async def start(self) -> None:
        """Start is a no-op here — the bot is started externally via run()."""
        logger.info("DiscordSource ready. Start the bot with create_bot(token).run(token).")

    async def stop(self) -> None:
        await super().stop()
        if self._voice_client and self._voice_client.is_connected():
            self._voice_client.stop_recording()
            await self._voice_client.disconnect()
            logger.info("Discord voice client disconnected.")
