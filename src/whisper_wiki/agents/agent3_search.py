"""
Agent 3 — Google Search for new terminologies (gemini-2.0-flash-lite).

Tasks:
  - Receive unknown/unfamiliar terms from Agent 1
  - Use Gemini's Google Search grounding to fetch definitions
  - Return structured definitions, context, and sources

Model: gemini-3.1-flash-lite via google-genai SDK
Rate limits: 15 RPM, 500 RPD, 250K TPM (up to 3 keys in rotation)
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


@dataclass
class SearchResult:
    """Result of a Google Search grounding lookup."""

    term: str
    definition: str = ""
    context: str = ""
    examples: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    category: str = "concept"
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class Agent3Result:
    """Output of Agent 3 for a batch of new terms."""

    segment_id: str
    terms_searched: list[str] = field(default_factory=list)
    results: list[SearchResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    api_key_used: str = ""


_SYSTEM_PROMPT = """\
You are a definition and context researcher. Given an unfamiliar term or phrase
heard in a conversation, use Google Search to find accurate information.

Provide a structured definition suitable for a knowledge base wiki entry.
Focus on: what it is, why it matters, how it's used, and authoritative sources.

Respond ONLY with JSON:
{
  "term": "the exact term searched",
  "definition": "clear, concise definition (2-3 sentences)",
  "context": "how/why this term appears in technical or domain conversations",
  "examples": ["example usage 1", "example usage 2"],
  "sources": ["URL or source 1", "URL or source 2"],
  "category": "technology|science|business|person|place|event|other"
}
"""


class Agent3Search:
    """Google Search agent using gemini-3.1-flash-lite with grounding."""

    MODEL = "gemini-3.1-flash-lite"

    def __init__(self, rate_limiter: RateLimiter) -> None:
        self._rate_limiter = rate_limiter
        # Clients keyed by API key string
        self._clients: dict[str, genai.Client] = {
            k: genai.Client(api_key=k)
            for k in settings.gemini_api_keys
        }
        if not self._clients:
            logger.warning("No Gemini API keys configured — Agent 3 is disabled.")
        else:
            logger.info(
                "Agent3Search initialized ({} keys, model={})",
                len(self._clients), self.MODEL
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True,
    )
    async def _search_term(self, term: str, api_key: str) -> SearchResult:
        """Execute a single Google-grounded search for one term."""
        client = self._clients[api_key]
        t_start = time.monotonic()

        response = await client.aio.models.generate_content(
            model=self.MODEL,
            contents=f'Define and explain this term for a technical knowledge base: "{term}"',
            config=genai_types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=512,
            ),
        )

        latency_ms = (time.monotonic() - t_start) * 1000
        raw_text = response.text or "{}"

        try:
            data: dict[str, Any] = json.loads(raw_text)
            return SearchResult(
                term=data.get("term", term),
                definition=data.get("definition", ""),
                context=data.get("context", ""),
                examples=data.get("examples", []),
                sources=data.get("sources", []),
                category=data.get("category", "concept"),
                latency_ms=latency_ms,
            )
        except json.JSONDecodeError as exc:
            logger.warning("Agent3 JSON parse error for '{}': {}", term, exc)
            return SearchResult(term=term, definition=raw_text[:500], latency_ms=latency_ms)

    async def process(self, segment_id: str, new_terms: list[str]) -> Agent3Result:
        """
        Search for a list of unfamiliar terms using Gemini with Google grounding.

        Args:
            segment_id: Source segment ID for tracking.
            new_terms: List of unknown terms from Agent 1.

        Returns:
            Agent3Result with SearchResult for each term.
        """
        result = Agent3Result(segment_id=segment_id)

        if not new_terms or not self._clients:
            return result

        total_t_start = time.monotonic()

        for term in new_terms:
            # Estimate ~100 tokens per search query
            api_key = await self._rate_limiter.acquire_gemini(tokens_estimate=150)
            if api_key is None:
                logger.warning("Agent3: no Gemini key available for term '{}'", term)
                result.results.append(
                    SearchResult(term=term, error="Rate limit: no available Gemini key")
                )
                continue

            try:
                search_result = await self._search_term(term, api_key)
                self._rate_limiter.record_gemini(api_key, tokens_used=150)
                result.terms_searched.append(term)
                result.results.append(search_result)
                result.api_key_used = api_key

                logger.info(
                    "Agent3 [{:.0f}ms]: searched '{}' → {}",
                    search_result.latency_ms,
                    term,
                    search_result.definition[:60],
                )
            except Exception as exc:
                logger.error("Agent3 search error for '{}': {}", term, exc)
                result.results.append(SearchResult(term=term, error=str(exc)))

        result.total_latency_ms = (time.monotonic() - total_t_start) * 1000
        return result
