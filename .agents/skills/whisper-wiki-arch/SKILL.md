---
name: whisper-wiki-arch
description: >
  Architecture decision workflow for the whisper-wiki project. Activates when
  asked to decide between options, choose a library, or design a component.
  Structures the decision with factors, tradeoffs, and implementation guidance.
---

# Whisper-Wiki Architecture Decision Workflow

When an architectural choice must be made, follow this structured process.

## Step 1 — Frame the Decision

```
Decision: [Choose between Option A and Option B for Component X]

Context:
- Why is this decision needed now?
- What constraints exist? (latency, memory, API limits, complexity)
- Who are the stakeholders? (developer, end user, future maintainer)
```

## Step 2 — Evaluate Against Project Principles

This project values (in order):

1. **Correctness** — produces accurate transcriptions and wiki entries
2. **Low latency** — subtitle display within 10-20s of speech
3. **Reliability** — graceful degradation when APIs fail
4. **Portability** — runs on CPU-only hardware; optional GPU acceleration
5. **Maintainability** — clear separation of layers; easy to swap components
6. **Cost efficiency** — respects rate limits; avoids unnecessary API calls

## Step 3 — Fill the Decision Template

```
Decision: I need to decide between [Option A] and [Option B] for [component].

Consider:
- Factor 1: [Latency impact]
- Factor 2: [Memory/resource usage]
- Factor 3: [API/rate limit interaction]
- Factor 4: [Ease of implementation]
- Factor 5: [Future extensibility]

Current constraints:
- Whisper: medium model, configurable cpu/cuda
- Gemini: 15 RPM / 500 RPD per key (up to 3 keys)
- Gemma: 1500 RPD, no token limit
- SQLite: source of truth, FTS5 enabled
- VectorIndex: interface-based (SQLite default, Chroma optional)

Recommend one with reasoning, and provide:
1. Implementation sketch (key classes/functions)
2. Migration path if we change our mind later
3. What to monitor to validate the decision
```

## Step 4 — Standard Decision Matrix

| Factor | Weight | Option A | Option B |
|---|---|---|---|
| Latency | High | score/5 | score/5 |
| Memory | Medium | score/5 | score/5 |
| Rate limit safety | High | score/5 | score/5 |
| Implementation effort | Low | score/5 | score/5 |
| Extensibility | Medium | score/5 | score/5 |
| **Weighted Total** | | | |

## Step 5 — Pre-decided Architecture Choices (do not re-open)

These decisions are already made. Do not propose alternatives:

| Component | Decision | Rationale |
|---|---|---|
| Package manager | `uv` | Fast, reproducible |
| Whisper backend | `faster-whisper` medium | Best accuracy/speed balance |
| Gemini/Gemma SDK | `google-genai` Python | Official; unified interface |
| Discord library | `py-cord` | Best Opus voice support |
| DB source-of-truth | `aiosqlite` + SQLModel + FTS5 | Portable, local-first |
| Vector backend | `VectorIndex` interface | Abstracted; Chroma is optional |
| Retrieval | Hybrid BM25 + vector + RRF | Best recall |
| HITL framework | FastAPI + WebSockets | Async-native |
| Config | `pydantic-settings` | Type-safe |
| Logging | `loguru` | Structured |
| Retries | `tenacity` | Battle-tested |
| Audio: Telegram | Deferred to v2 | Scope reduction |

## Step 6 — Provide Implementation Guidance

For the chosen option, provide:

```python
# Implementation sketch
class ChosenComponent:
    """Brief docstring explaining the choice."""
    
    def __init__(self, config: Settings):
        # Key initialization
        ...
    
    async def key_method(self) -> ReturnType:
        # Core logic
        ...
```

And note:
- **What to watch**: metrics to monitor the decision's effectiveness
- **Rollback plan**: how to switch to the alternative if needed
- **Related ADR**: reference to any related architecture decisions
