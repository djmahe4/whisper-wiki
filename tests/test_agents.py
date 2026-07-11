"""Tests for the rate limiter."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import pytest

from whisper_wiki.agents.rate_limiter import RateLimiter, _KeyState, _pt_midnight_utc


@pytest.fixture
def limiter_with_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_1", "key_aaa")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key_bbb")
    # Reload settings
    from importlib import reload
    import whisper_wiki.config as cfg
    reload(cfg)
    from whisper_wiki.config import Settings
    with patch("whisper_wiki.agents.rate_limiter.settings", Settings(
        gemini_api_key_1="key_aaa",
        gemini_api_key_2="key_bbb",
        gemini_rpm_limit=15,
        gemini_rpd_limit=500,
        gemini_tpm_limit=250_000,
        gemma_rpd_limit=1500,
    )):
        yield RateLimiter()


@pytest.mark.asyncio
async def test_acquire_gemini_returns_key(limiter_with_keys):
    key = await limiter_with_keys.acquire_gemini(tokens_estimate=100)
    assert key in ("key_aaa", "key_bbb")


@pytest.mark.asyncio
async def test_record_gemini_increments_rpd(limiter_with_keys):
    key = await limiter_with_keys.acquire_gemini(tokens_estimate=50)
    assert key is not None
    limiter_with_keys.record_gemini(key, tokens_used=50)
    ks = next(k for k in limiter_with_keys._gemini_keys if k.api_key == key)
    assert ks.rpd_count == 1


@pytest.mark.asyncio
async def test_gemini_rpm_limit_blocks_when_all_full(limiter_with_keys):
    """Fill all keys to their RPM limit and verify None is eventually returned."""
    # Manually flood the rpm_window for all keys
    now = time.monotonic()
    for ks in limiter_with_keys._gemini_keys:
        for _ in range(15):  # RPM limit = 15
            ks.rpm_window.append(now)

    # With max 2 retry passes × 5s sleep each, this will time out quickly in tests
    with patch("asyncio.sleep", return_value=None):
        key = await limiter_with_keys.acquire_gemini(tokens_estimate=50)
    assert key is None


@pytest.mark.asyncio
async def test_gemma_rpd_limit(limiter_with_keys):
    from whisper_wiki.config import Settings
    with patch("whisper_wiki.agents.rate_limiter.settings", Settings(
        gemma_rpd_limit=2,
    )):
        allowed1 = await limiter_with_keys.acquire_gemma("26b")
        limiter_with_keys.record_gemma("26b")
        allowed2 = await limiter_with_keys.acquire_gemma("26b")
        limiter_with_keys.record_gemma("26b")
        # Third request should hit RPD limit
        limiter_with_keys._gemma_26b.rpd_count = 2
        limiter_with_keys._gemma_26b.rpd_reset_at = time.time() + 3600  # future
        blocked = await limiter_with_keys.acquire_gemma("26b")
        assert blocked is False


def test_pt_midnight_utc_is_future():
    reset = _pt_midnight_utc()
    assert reset > time.time()


def test_status_returns_all_keys(limiter_with_keys):
    status = limiter_with_keys.status()
    assert len(status["gemini_keys"]) == 2
    assert "gemma_26b_rpd" in status
    assert "gemma_31b_rpd" in status
