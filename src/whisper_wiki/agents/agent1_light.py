"""
Agent 1 — Light Reasoning (gemma-4-26b-a4b-it).

Tasks:
  - Entity extraction: people, places, concepts, technical terms
  - Novelty detection: is this a new topic or known concept?
  - Segment summarization
  - Flag segments that need deep processing (Agent 2)
  - Flag unknown terms that need search (Agent 3)

Model: gemma-4-26b-a4b-it via google-genai SDK
Rate limits: 1500 RPD, no RPM/TPM limit
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types as genai_types
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from whisper_wiki.agents.rate_limiter import RateLimiter
from whisper_wiki.config import settings
from whisper_wiki.transcription.whisper_engine import TranscriptSegment


@dataclass
class Agent1Result:
    """Output of Agent 1 light reasoning."""

    segment_id: str
    summary: str = ""
    entities: list[dict[str, str]] = field(default_factory=list)  # [{name, type, description}]
    known_topics: list[str] = field(default_factory=list)
    new_terms: list[str] = field(default_factory=list)   # → Agent 3 for search
    needs_deep_processing: bool = False                    # → Agent 2 for wiki
    confidence: float = 1.0
    latency_ms: float = 0.0
    error: str | None = None


_SYSTEM_PROMPT = """\
You are a fast, precise entity extractor for a real-time knowledge base.
Given a short transcript segment, extract:
1. Key entities (people, places, organizations, technical concepts)
2. Any new or unfamiliar terms that may need a web search definition
3. Whether the segment contains enough information to update a wiki

Respond ONLY with a JSON object matching this exact schema:
{
  "summary": "one-sentence summary of this segment",
  "entities": [{"name": "...", "type": "person|place|org|concept|term", "description": "..."}],
  "known_topics": ["topic1", "topic2"],
  "new_terms": ["unfamiliar_term1"],
  "needs_deep_processing": true,
  "confidence": 0.95
}
"""


class Agent1Light:
    """Light reasoning agent using gemma-4-26b-a4b-it."""

    MODEL = "gemma-4-26b-it"  # Use via google-genai with Gemma key

    def __init__(self, rate_limiter: RateLimiter) -> None:
        self._rate_limiter = rate_limiter
        self._client = genai.Client(api_key=settings.gemma_26b_api_key)
        logger.info("Agent1Light initialized (model={})", self.MODEL)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    async def _call_api(self, prompt: str) -> str:
        """Call the Gemma API with retry on transient errors."""
        response = await self._client.aio.models.generate_content(
            model=self.MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=512,
            ),
        )
        return response.text or ""

    async def process(self, segment: TranscriptSegment) -> Agent1Result:
        """
        Process a transcript segment and extract entities + novelty signals.

        Args:
            segment: A TranscriptSegment from the Whisper engine.

        Returns:
            Agent1Result with extracted entities, new terms, and routing flags.
        """
        result = Agent1Result(segment_id=segment.id)

        # Rate limit check
        if not await self._rate_limiter.acquire_gemma("26b"):
            result.error = "Gemma 26B daily limit reached"
            logger.warning("Agent1: Gemma 26B RPD limit reached, skipping segment {}", segment.id[:8])
            return result

        prompt = (
            f"Transcript segment (duration: {segment.duration_s:.1f}s):\n"
            f'"""{segment.text}"""'
        )

        t_start = time.monotonic()
        try:
            raw = await self._call_api(prompt)
            self._rate_limiter.record_gemma("26b")
            result.latency_ms = (time.monotonic() - t_start) * 1000

            data: dict[str, Any] = json.loads(raw)
            result.summary = data.get("summary", "")
            result.entities = data.get("entities", [])
            result.known_topics = data.get("known_topics", [])
            result.new_terms = data.get("new_terms", [])
            result.needs_deep_processing = bool(data.get("needs_deep_processing", False))
            result.confidence = float(data.get("confidence", 1.0))

            logger.info(
                "Agent1 [{:.0f}ms]: {} entities, {} new terms, deep={}",
                result.latency_ms,
                len(result.entities),
                len(result.new_terms),
                result.needs_deep_processing,
            )
        except json.JSONDecodeError as exc:
            result.error = f"JSON parse error: {exc}"
            logger.error("Agent1 JSON parse error for segment {}: {}", segment.id[:8], exc)
        except Exception as exc:
            result.error = str(exc)
            logger.error("Agent1 API error for segment {}: {}", segment.id[:8], exc)

        return result
