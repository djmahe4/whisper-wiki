"""
Agent Supervisor — routes transcript segments through the 3-agent pipeline.

Flow:
  TranscriptSegment
      → Agent1 (always): entity extraction, novelty detection
          ├─ new_terms → Agent3 (async): Google Search
          └─ needs_deep_processing → Agent2: wiki management
              → WikiStore: create/update/merge/link entry

Context window management: maintains a rolling 50-segment conversation history
within the 256K Gemma context limit.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from collections import deque

from loguru import logger

from whisper_wiki.agents.agent1_light import Agent1Light, Agent1Result
from whisper_wiki.agents.agent2_wiki import Agent2Wiki, WikiDecision, WikiAction
from whisper_wiki.agents.agent3_search import Agent3Search, Agent3Result
from whisper_wiki.agents.rate_limiter import RateLimiter
from whisper_wiki.transcription.whisper_engine import TranscriptSegment
from whisper_wiki.wiki.store import WikiStore


@dataclass
class PipelineResult:
    """Complete result of processing one transcript segment through the pipeline."""

    segment: TranscriptSegment
    agent1: Agent1Result | None = None
    agent2: WikiDecision | None = None
    agent3: Agent3Result | None = None
    wiki_entry_id: str | None = None
    total_latency_ms: float = 0.0


class AgentSupervisor:
    """
    Orchestrates the 3-agent pipeline for each transcript segment.

    Instantiated once and reused for the session lifetime.
    """

    # Maximum recent segments to include as context (roughly 50 × ~30 tokens = 1500 tokens)
    MAX_CONTEXT_SEGMENTS = 50

    def __init__(self, wiki_store: WikiStore) -> None:
        self._rate_limiter = RateLimiter()
        self._agent1 = Agent1Light(self._rate_limiter)
        self._agent2 = Agent2Wiki(self._rate_limiter)
        self._agent3 = Agent3Search(self._rate_limiter)
        self._wiki_store = wiki_store

        # Rolling conversation context
        self._context: deque[str] = deque(maxlen=self.MAX_CONTEXT_SEGMENTS)

        # Metrics
        self._metrics: dict[str, list[float]] = {
            "agent1_latency": [],
            "agent2_latency": [],
            "agent3_latency": [],
            "pipeline_latency": [],
        }
        logger.info("AgentSupervisor initialized.")

    async def process(self, segment: TranscriptSegment) -> PipelineResult:
        """
        Route a single transcript segment through the agent pipeline.

        Agent 1 runs first (always). Agent 2 and Agent 3 run concurrently
        if triggered by Agent 1's output.
        """
        t_start = time.monotonic()
        result = PipelineResult(segment=segment)

        # ── Step 1: Agent 1 (always runs) ──────────────────────────────────
        try:
            result.agent1 = await self._agent1.process(segment)
            if result.agent1.latency_ms:
                self._metrics["agent1_latency"].append(result.agent1.latency_ms)
        except Exception as exc:
            logger.error("Supervisor: Agent1 failed for segment {}: {}", segment.id[:8], exc)
            result.total_latency_ms = (time.monotonic() - t_start) * 1000
            return result

        # Update rolling context
        self._context.append(f"[{segment.source}] {segment.text}")

        a1 = result.agent1

        # ── Step 2: Concurrent Agent 2 + Agent 3 (conditional) ─────────────
        tasks: list[asyncio.Task] = []  # type: ignore[type-arg]
        agent2_task = agent3_task = None

        if a1.needs_deep_processing and not a1.error:
            wiki_titles = await self._wiki_store.list_titles()
            agent2_task = asyncio.create_task(
                self._agent2.process(segment, a1, existing_wiki_titles=wiki_titles)
            )
            tasks.append(agent2_task)

        if a1.new_terms and not a1.error:
            agent3_task = asyncio.create_task(
                self._agent3.process(segment.id, a1.new_terms)
            )
            tasks.append(agent3_task)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # ── Step 3: Collect results ─────────────────────────────────────────
        if agent2_task and not agent2_task.cancelled():
            try:
                decision: WikiDecision = agent2_task.result()
                result.agent2 = decision
                if decision.latency_ms:
                    self._metrics["agent2_latency"].append(decision.latency_ms)

                # Persist to wiki store
                if decision.action not in (WikiAction.SKIP,) and decision.target_title:
                    entry_id = await self._wiki_store.upsert(
                        title=decision.target_title,
                        content=decision.content_markdown,
                        category=decision.category,
                        source_segment_ids=[segment.id],
                        related_titles=decision.related_titles,
                    )
                    result.wiki_entry_id = entry_id
                    logger.info(
                        "Wiki {}: '{}' (id={})",
                        decision.action.value.upper(),
                        decision.target_title[:40],
                        entry_id[:8],
                    )
            except Exception as exc:
                logger.error("Supervisor: Agent2 result error: {}", exc)

        if agent3_task and not agent3_task.cancelled():
            try:
                search_result: Agent3Result = agent3_task.result()
                result.agent3 = search_result
                if search_result.total_latency_ms:
                    self._metrics["agent3_latency"].append(search_result.total_latency_ms)

                # Store search results as wiki entries
                for sr in search_result.results:
                    if sr.definition and not sr.error:
                        await self._wiki_store.upsert(
                            title=sr.term,
                            content=(
                                f"# {sr.term}\n\n"
                                f"**Category**: {sr.category}\n\n"
                                f"## Definition\n{sr.definition}\n\n"
                                f"## Context\n{sr.context}\n\n"
                                f"## Examples\n"
                                + "\n".join(f"- {e}" for e in sr.examples)
                                + "\n\n## Sources\n"
                                + "\n".join(f"- {s}" for s in sr.sources)
                            ),
                            category=sr.category,
                            source_segment_ids=[segment.id],
                            related_titles=[],
                        )
            except Exception as exc:
                logger.error("Supervisor: Agent3 result error: {}", exc)

        result.total_latency_ms = (time.monotonic() - t_start) * 1000
        self._metrics["pipeline_latency"].append(result.total_latency_ms)

        logger.debug(
            "Pipeline complete [{:.0f}ms]: seg={} wiki={}",
            result.total_latency_ms,
            segment.id[:8],
            result.wiki_entry_id[:8] if result.wiki_entry_id else "none",
        )
        return result

    def get_metrics(self) -> dict:
        """Return aggregated pipeline metrics."""

        def avg(lst: list[float]) -> float:
            return sum(lst) / len(lst) if lst else 0.0

        return {
            "agent1_avg_latency_ms": avg(self._metrics["agent1_latency"]),
            "agent2_avg_latency_ms": avg(self._metrics["agent2_latency"]),
            "agent3_avg_latency_ms": avg(self._metrics["agent3_latency"]),
            "pipeline_avg_latency_ms": avg(self._metrics["pipeline_latency"]),
            "total_segments_processed": len(self._metrics["pipeline_latency"]),
            "rate_limiter_status": self._rate_limiter.status(),
        }
