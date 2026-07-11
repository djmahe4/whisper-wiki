---
name: whisper-wiki-debug
description: >
  Debugging workflow for the whisper-wiki project. Activates when the user
  reports an error, traceback, test failure, or unexpected behavior.
  Follows a structured diagnosis: error classification → root cause → fix → prevention.
---

# Whisper-Wiki Debugging Workflow

When a bug is reported, follow this structured diagnosis process.

## Step 1 — Capture the Full Context

Fill in this template from the user's report:

```
Error: [One-line description of what went wrong]

When: [Action being performed, e.g., "starting Discord audio capture"]

Code (relevant snippet):
[paste code here]

Traceback:
[paste full traceback here]

Environment:
- Python: [version]
- WHISPER_DEVICE: cpu | cuda
- WHISPER_MODEL: medium
- Running: [main.py --source mic | discord | telegram]
```

## Step 2 — Classify the Error

| Category | Examples | Common Fix |
|---|---|---|
| **Audio** | `OSError: [Errno -9996]`, `PyAudio not found` | Check device index, sample rate, channels |
| **Whisper** | `CUDA out of memory`, `Model not found` | Reduce model size or switch to cpu |
| **API / Rate Limit** | `429 Too Many Requests`, `ResourceExhausted` | Check `RateLimiter` state; rotate key |
| **Discord** | `VoiceClient not connected`, `Opus not loaded` | Install libopus; check bot permissions |
| **Database** | `OperationalError: no such table`, `IntegrityError` | Run migrations; check schema |
| **WebSocket** | `ConnectionClosedError`, `Client disconnected` | Check HITL delay offset; handle reconnect |
| **Config** | `ValidationError`, `Field required` | Check `.env` file; verify pydantic-settings |
| **Async** | `RuntimeWarning: coroutine was never awaited` | Missing `await`; check async context |

## Step 3 — Root Cause Analysis

Ask these questions:
1. Is the error deterministic or intermittent? → If intermittent: likely rate limit or race condition
2. Does it happen on startup or mid-session? → Startup: config/init issue; mid-session: state/memory
3. Which component raised the error? → Audio / Transcription / Agent / Wiki / HITL
4. Was this working before? → Check recent changes in that module

## Step 4 — Provide the Fix

Structure the fix response as:

```
Root Cause:
[Explain why the error occurred]

Fix (src/whisper_wiki/...):
[Show the corrected code with diff context]

Prevention:
[What guard/check/validation to add to prevent recurrence]

Test:
[Minimal test case or command to verify the fix]
```

## Step 5 — Common Whisper-Wiki Bugs & Fixes

### Rate limit exhausted mid-session
```python
# Bug: RateLimiter not checking RPM window correctly
# Fix: use a sliding window deque, not just a counter
from collections import deque
import time

class SlidingWindowRPM:
    def __init__(self, max_rpm: int):
        self.max_rpm = max_rpm
        self.requests: deque[float] = deque()

    def is_allowed(self) -> bool:
        now = time.monotonic()
        # Remove requests older than 60s
        while self.requests and self.requests[0] < now - 60:
            self.requests.popleft()
        return len(self.requests) < self.max_rpm

    def record(self) -> None:
        self.requests.append(time.monotonic())
```

### WebRTC VAD blocking the event loop
```python
# Bug: webrtcvad.process() called synchronously in async context
# Fix: run in executor
import asyncio
loop = asyncio.get_event_loop()
is_speech = await loop.run_in_executor(None, vad.is_speech, frame, sample_rate)
```

### faster-whisper segments generator not async
```python
# Bug: segments, _ = model.transcribe(...) blocks event loop
# Fix: run in thread pool executor
segments, info = await asyncio.get_event_loop().run_in_executor(
    None, model.transcribe, audio_array
)
```

### Discord Opus decode producing wrong sample rate
```python
# Fix: ensure decoder is set to 16kHz mono for Whisper
decoder = opuslib.Decoder(16000, 1)  # 16kHz, mono
```

### SQLite FTS5 query syntax error
```python
# Bug: user input passed directly to FTS5 query
# Fix: escape special FTS5 characters
def escape_fts5(query: str) -> str:
    return '"' + query.replace('"', '""') + '"'
```
