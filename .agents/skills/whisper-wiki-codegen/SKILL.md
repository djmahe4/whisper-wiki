---
name: whisper-wiki-codegen
description: >
  Structured code-generation workflow for the whisper-wiki project.
  Use when asked to implement, write code, build, or scaffold any component.
  Enforces a consistent Task / Requirements / Constraints / Output format
  so every generated module is complete, tested, and rate-limit-aware.
---

# Whisper-Wiki Code Generation Workflow

When asked to implement any component of the whisper-wiki system, follow this structured workflow:

## Step 1 — Parse the Task

Extract from the user's request:
- **Component**: which module/file is being built
- **Purpose**: what it does in the system
- **Inputs/Outputs**: what it consumes and produces

## Step 2 — Fill in the Prompt Template

```
Task: [One-sentence description, e.g., "Implement the RateLimiter class for Gemini API key rotation"]

Component: src/whisper_wiki/agents/rate_limiter.py

Requirements:
- [Functional requirement 1]
- [Functional requirement 2]
- [Functional requirement 3]

Constraints (always include):
- Must handle up to 3 Gemini API keys
- Must track RPM (15 max), RPD (500 max), TPM (250K max) per key
- RPD resets at midnight PT (00:00 PT / 08:00 UTC)
- Gemma models: 1500 RPD, no RPM/TPM limit
- Gemini Flash-Lite: 15 RPM, 500 RPD, 250K TPM
- All config via pydantic-settings / environment variables
- Use loguru for logging
- Use tenacity for retries on API calls
- Fully async (asyncio)

Output:
- Complete Python module with all imports
- Class definition with full docstring
- All methods with type annotations
- Usage example in __main__ or as a doctest
```

## Step 3 — Generate Code

Apply the output contract from `whisper-wiki-dev`:
1. Complete, runnable code with all imports
2. Proper error handling (`try/except`, custom exceptions)
3. Config from `pydantic-settings`
4. `loguru` logging at key points
5. Rate-limit awareness on every API call
6. Performance comments on hot paths
7. Python 3.10+ type annotations

## Step 4 — Task Breakdown for Complex Components

If the component is large, split into sub-tasks:

```
Component: src/whisper_wiki/agents/supervisor.py

Sub-tasks:
1. [ ] Define AgentSupervisor class with routing logic
2. [ ] Implement _route_to_agent1() — entity extraction
3. [ ] Implement _route_to_agent2() — wiki management
4. [ ] Implement _route_to_agent3() — search for new terms
5. [ ] Implement sliding context window (256K limit)
6. [ ] Add metrics tracking (latency per agent)
7. [ ] Write unit tests in tests/test_supervisor.py
```

## Step 5 — Verification Checklist

Before presenting the code, verify:
- [ ] All imports resolve (no missing deps)
- [ ] `config.py` fields are referenced, not hardcoded strings
- [ ] Every API call is wrapped with `RateLimiter.acquire()`
- [ ] `loguru` logger is imported and used
- [ ] Return types are annotated
- [ ] `asyncio`-compatible (no blocking calls in async functions)

## Common Patterns in This Codebase

### Async generator for audio
```python
async def stream_audio(self) -> AsyncGenerator[np.ndarray, None]:
    ...
```

### Rate-limited API call
```python
async with rate_limiter.acquire("gemini", tokens_estimate=500):
    response = await client.models.generate_content(...)
```

### Wiki store upsert
```python
entry = await wiki_store.upsert(title, content, source_segment_ids)
```

### WebSocket broadcast with delay
```python
await asyncio.sleep(settings.hitl_delay_offset)
await manager.broadcast(segment.model_dump_json())
```
