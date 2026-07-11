"""
Agent 2 — Deep Reasoning & Wiki Management (gemma-4-31b-it).

Tasks:
  - Decide whether to CREATE a new wiki entry or UPDATE an existing one
  - Generate/update structured wiki content (Markdown)
  - Maintain cross-references between wiki entries
  - Use thinking mode for complex reasoning

Model: gemma-4-31b-it via google-genai SDK (thinking mode enabled)
Rate limits: 1500 RPD, no RPM/TPM limit
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from google import genai
from google.genai import types as genai_types
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from whisper_wiki.agents.rate_limiter import RateLimiter
from whisper_wiki.agents.agent1_light import Agent1Result
from whisper_wiki.config import settings
from whisper_wiki.transcription.whisper_engine import TranscriptSegment


class WikiAction(str, Enum):
    CREATE = "create"
    UPDATE = "update"
    MERGE = "merge"
    LINK = "link"
    SKIP = "skip"


@dataclass
class WikiDecision:
    """Output of Agent 2 wiki management decision."""

    segment_id: str
    action: WikiAction = WikiAction.SKIP
    target_title: str = ""          # Title of the wiki entry to create/update
    content_markdown: str = ""      # Full wiki entry content in Markdown
    category: str = "general"
    related_titles: list[str] = field(default_factory=list)  # Cross-links
    reasoning: str = ""             # Agent's reasoning (from thinking mode)
    latency_ms: float = 0.0
    error: str | None = None


_SYSTEM_PROMPT = """\
You are a meticulous knowledge base curator for a live wiki.
Given a transcript segment and entity analysis, decide how to update the wiki.

You must:
1. Determine if a new wiki entry should be created or an existing one updated
2. Write the wiki content in clean, structured Markdown
3. Identify related wiki topics for cross-linking
4. Be conservative — only create entries for substantive information

Wiki entry format:
# [Title]
**Category**: [category]
**Tags**: [comma-separated tags]

## Summary
[1-2 sentence overview]

## Details
[Structured content]

## Related Topics
- [[Related Topic 1]]
- [[Related Topic 2]]

## Sources
- Transcript at [timestamp]

Respond ONLY with JSON matching this schema:
{
  "action": "create|update|merge|link|skip",
  "target_title": "Entry Title",
  "content_markdown": "# Title\\n...",
  "category": "technology|person|place|concept|event|other",
  "related_titles": ["Title1", "Title2"],
  "reasoning": "Brief explanation of the decision"
}
"""


class Agent2Wiki:
    """Deep reasoning wiki management agent using gemma-4-31b-it."""

    MODEL = "gemma-4-31b-it"

    def __init__(self, rate_limiter: RateLimiter) -> None:
        self._rate_limiter = rate_limiter
        self._client = genai.Client(api_key=settings.gemma_31b_api_key)
        logger.info("Agent2Wiki initialized (model={}, thinking=enabled)", self.MODEL)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True,
    )
    async def _call_api(self, prompt: str) -> str:
        """Call Gemma 31B with thinking mode enabled."""
        response = await self._client.aio.models.generate_content(
            model=self.MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.2,
                max_output_tokens=2048,
                thinking_config=genai_types.ThinkingConfig(
                    include_thoughts=False  # Thoughts consumed internally
                ),
            ),
        )
        return response.text or ""

    async def process(
        self,
        segment: TranscriptSegment,
        agent1_result: Agent1Result,
        existing_wiki_titles: list[str] | None = None,
    ) -> WikiDecision:
        """
        Decide wiki action and generate/update content.

        Args:
            segment: Original transcript segment.
            agent1_result: Entity extraction from Agent 1.
            existing_wiki_titles: Current wiki entry titles for context.

        Returns:
            WikiDecision with action and Markdown content.
        """
        decision = WikiDecision(segment_id=segment.id)

        if not await self._rate_limiter.acquire_gemma("31b"):
            decision.error = "Gemma 31B daily limit reached"
            decision.action = WikiAction.SKIP
            return decision

        titles_context = (
            f"Existing wiki entries: {', '.join(existing_wiki_titles[:50])}"
            if existing_wiki_titles
            else "No existing wiki entries yet."
        )

        prompt = f"""
{titles_context}

Transcript segment:
\"\"\"{segment.text}\"\"\"

Entity analysis from pre-processing:
- Summary: {agent1_result.summary}
- Entities: {json.dumps(agent1_result.entities, indent=2)}
- Known topics: {agent1_result.known_topics}
- New terms found: {agent1_result.new_terms}

Decide the appropriate wiki action and generate the content.
"""

        t_start = time.monotonic()
        try:
            raw = await self._call_api(prompt)
            self._rate_limiter.record_gemma("31b")
            decision.latency_ms = (time.monotonic() - t_start) * 1000

            data: dict[str, Any] = json.loads(raw)
            decision.action = WikiAction(data.get("action", "skip"))
            decision.target_title = data.get("target_title", "")
            decision.content_markdown = data.get("content_markdown", "")
            decision.category = data.get("category", "general")
            decision.related_titles = data.get("related_titles", [])
            decision.reasoning = data.get("reasoning", "")

            logger.info(
                "Agent2 [{:.0f}ms]: action={} title='{}' related={}",
                decision.latency_ms,
                decision.action.value,
                decision.target_title[:40],
                len(decision.related_titles),
            )
        except json.JSONDecodeError as exc:
            decision.error = f"JSON parse error: {exc}"
            decision.action = WikiAction.SKIP
            logger.error("Agent2 JSON parse error: {}", exc)
        except Exception as exc:
            decision.error = str(exc)
            decision.action = WikiAction.SKIP
            logger.error("Agent2 API error: {}", exc)

        return decision
