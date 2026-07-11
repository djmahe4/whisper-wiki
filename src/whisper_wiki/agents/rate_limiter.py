"""
Multi-key rate limiter for Gemini and Gemma API calls.

Tracks RPM, RPD, and TPM per API key. Rotates between up to 3 Gemini keys.
RPD resets at midnight Pacific Time (00:00 PT = 08:00 UTC).
Gemma models: 1500 RPD, no RPM/TPM limit.
Gemini Flash-Lite: 15 RPM, 500 RPD, 250K TPM.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Literal

from loguru import logger

from whisper_wiki.config import settings

ModelFamily = Literal["gemma_26b", "gemma_31b", "gemini"]

# Pacific Time is UTC-8 (or UTC-7 in PDT; using UTC-8 is conservative)
PT_OFFSET = timedelta(hours=-8)


def _pt_midnight_utc() -> float:
    """Return the UTC timestamp of the next midnight PT."""
    now_utc = datetime.now(timezone.utc)
    now_pt = now_utc + PT_OFFSET
    next_midnight_pt = (now_pt + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return (next_midnight_pt - PT_OFFSET).timestamp()


@dataclass
class _KeyState:
    """Per-key usage counters for Gemini."""

    api_key: str
    rpm_window: deque[float] = field(default_factory=deque)   # timestamps of requests in last 60s
    rpd_count: int = 0
    tpm_window: deque[tuple[float, int]] = field(default_factory=deque)  # (ts, tokens) last 60s
    rpd_reset_at: float = field(default_factory=_pt_midnight_utc)

    def refresh_rpd(self) -> None:
        """Reset daily counters if midnight PT has passed."""
        if time.time() >= self.rpd_reset_at:
            logger.info("Resetting RPD counter for key ...{}", self.api_key[-6:])
            self.rpd_count = 0
            self.rpd_reset_at = _pt_midnight_utc()

    def prune_rpm_window(self) -> None:
        now = time.monotonic()
        while self.rpm_window and self.rpm_window[0] < now - 60:
            self.rpm_window.popleft()

    def prune_tpm_window(self) -> None:
        now = time.monotonic()
        while self.tpm_window and self.tpm_window[0][0] < now - 60:
            self.tpm_window.popleft()

    @property
    def current_rpm(self) -> int:
        self.prune_rpm_window()
        return len(self.rpm_window)

    @property
    def current_tpm(self) -> int:
        self.prune_tpm_window()
        return sum(t for _, t in self.tpm_window)


@dataclass
class _GemmaState:
    """Per-model RPD counter for Gemma (no RPM/TPM limit)."""

    model: str
    rpd_count: int = 0
    rpd_reset_at: float = field(default_factory=_pt_midnight_utc)

    def refresh_rpd(self) -> None:
        if time.time() >= self.rpd_reset_at:
            logger.info("Resetting RPD counter for {}", self.model)
            self.rpd_count = 0
            self.rpd_reset_at = _pt_midnight_utc()


class RateLimiter:
    """
    Thread-safe, async-compatible rate limiter for all API keys.

    Usage:
        rl = RateLimiter()
        key = await rl.acquire_gemini(tokens_estimate=200)
        # ... make API call ...
        rl.record_gemini(key, tokens_used=180)
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

        # Gemini keys
        self._gemini_keys: list[_KeyState] = [
            _KeyState(api_key=k)
            for k in settings.gemini_api_keys
        ]
        if not self._gemini_keys:
            logger.warning("No Gemini API keys configured — Agent 3 (search) will be disabled.")

        # Gemma models
        self._gemma_26b = _GemmaState(model="gemma-4-26b-a4b-it")
        self._gemma_31b = _GemmaState(model="gemma-4-31b-it")

    # ─── Gemini ─────────────────────────────────────────────────────────────

    async def acquire_gemini(self, tokens_estimate: int = 100) -> str | None:
        """
        Return the API key with the most headroom, or None if all are exhausted.

        Waits up to 65 seconds if all keys are at RPM limit before giving up.
        """
        async with self._lock:
            for _ in range(2):  # two passes: first try, then after backoff
                best_key = self._pick_gemini_key(tokens_estimate)
                if best_key:
                    return best_key.api_key
                # All keys at RPM limit — wait for the oldest request to expire
                await asyncio.sleep(5)

        logger.warning("All Gemini keys exhausted — skipping Agent 3 call.")
        return None

    def _pick_gemini_key(self, tokens_estimate: int) -> _KeyState | None:
        """Return the key with lowest RPM usage that has headroom."""
        available: list[_KeyState] = []
        for ks in self._gemini_keys:
            ks.refresh_rpd()
            if (
                ks.current_rpm < settings.gemini_rpm_limit
                and ks.rpd_count < settings.gemini_rpd_limit
                and ks.current_tpm + tokens_estimate < settings.gemini_tpm_limit
            ):
                available.append(ks)

        if not available:
            logger.debug(
                "Gemini rate limit reached on all {} keys. RPM={}/{} RPD={}/{}",
                len(self._gemini_keys),
                [k.current_rpm for k in self._gemini_keys],
                settings.gemini_rpm_limit,
                [k.rpd_count for k in self._gemini_keys],
                settings.gemini_rpd_limit,
            )
            return None

        # Pick the key with the lowest current RPM
        return min(available, key=lambda k: k.current_rpm)

    def record_gemini(self, api_key: str, tokens_used: int) -> None:
        """Record a completed Gemini API call."""
        ks = next((k for k in self._gemini_keys if k.api_key == api_key), None)
        if ks is None:
            return
        now = time.monotonic()
        ks.rpm_window.append(now)
        ks.tpm_window.append((now, tokens_used))
        ks.rpd_count += 1
        logger.debug(
            "Gemini key ...{}: RPM={} RPD={} TPM={}",
            api_key[-6:], ks.current_rpm, ks.rpd_count, ks.current_tpm,
        )

    # ─── Gemma ──────────────────────────────────────────────────────────────

    async def acquire_gemma(self, model: Literal["26b", "31b"]) -> bool:
        """
        Check if a Gemma request can proceed (RPD only).
        Returns True if allowed, False if daily limit reached.
        """
        state = self._gemma_26b if model == "26b" else self._gemma_31b
        async with self._lock:
            state.refresh_rpd()
            if state.rpd_count >= settings.gemma_rpd_limit:
                logger.warning(
                    "Gemma {} RPD limit reached ({}/{})",
                    model, state.rpd_count, settings.gemma_rpd_limit,
                )
                return False
            return True

    def record_gemma(self, model: Literal["26b", "31b"]) -> None:
        """Record a completed Gemma API call."""
        state = self._gemma_26b if model == "26b" else self._gemma_31b
        state.rpd_count += 1
        logger.debug("Gemma {} RPD: {}/{}", model, state.rpd_count, settings.gemma_rpd_limit)

    # ─── Status ─────────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Return current usage stats for monitoring."""
        return {
            "gemini_keys": [
                {
                    "key_suffix": k.api_key[-6:],
                    "rpm": k.current_rpm,
                    "rpd": k.rpd_count,
                    "tpm": k.current_tpm,
                }
                for k in self._gemini_keys
            ],
            "gemma_26b_rpd": self._gemma_26b.rpd_count,
            "gemma_31b_rpd": self._gemma_31b.rpd_count,
        }
