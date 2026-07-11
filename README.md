# Live Wiki Agent System (Whisper + 3-Tier AI Models)

A local-first, real-time speech-to-wiki application that captures audio (via Microphone or Discord Voice Chat), transcribes it in real-time using `faster-whisper`, feeds the transcript segments through a 3-tier pipeline of Google Gemma and Gemini AI models, and constructs a live, searchable knowledge-base wiki. Includes a parallel Human-in-the-Loop (HITL) subtitle correction interface with a configurable offset delay.

---

## Tech Stack

- **Language**: Python 3.10+
- **Transcription**: `faster-whisper` (CTranslate2 backend)
- **VAD (Voice Activity Detection)**: `webrtcvad`
- **Orchestration**: `asyncio` + `anyio`
- **AI Models & SDK**: `google-genai` Python SDK
  - **Light reasoning**: `gemma-4-26b-it` (Entity extraction & novelty classification)
  - **Deep reasoning**: `gemma-4-31b-it` (Wiki management, updates, thinking mode enabled)
  - **Search agent**: `gemini-3.1-flash-lite` (Google Search grounding for unknown terminologies)
- **Database (Source of Truth)**: `aiosqlite` + `SQLModel` + SQLite FTS5 (for fast keyword search)
- **Vector Storage**: `VectorIndex` interface with `SQLiteVectorIndex` (brute-force cosine default) and `ChromaVectorIndex` (optional persistence backend)
- **Web App / Dashboard**: FastAPI + WebSockets + Vanilla CSS & HTML
- **Opus Audio Decoding**: `py-cord` (Discord voice client)
- **HITL Dashboard**: FastAPI + WebSockets with adjustable 15s offset delay for manual corrections
- **Dependencies & Setup**: `uv` package manager

---

## Key Features

- **Real-Time Ingestion**: Support for Microphone and Discord voice channels (Opus decoding and 48kHz to 16kHz resampling).
- **VAD Segmentation**: Minimal silence threshold checking via `webrtcvad` to ensure only vocal segments are transcribed.
- **3-Tier AI Pipeline**: Rotating rate-limiting structure using Gemma 26B, Gemma 31B (Thinking enabled), and gemini-3.1-flash-lite.
- **Human-in-the-Loop Correction**: Web subtitle dashboard streaming text with a configurable offset delay (e.g. 15s), allowing users to review and edit transcriptions before database entry.
- **Hybrid Retrieval**: Combine BM25 keyword matching (SQLite FTS5) and semantic vector similarity (SentenceTransformers) through Reciprocal Rank Fusion.


## Prerequisites

- **Python 3.10+** (Python 3.12 recommended)
- **FFmpeg** (installed on system path for audio processing)
- **PortAudio** (required for `pyaudio` and `sounddevice` microphone capture)
- **Libopus** (required if decoding Discord Voice Chat audio)
- **Git**

---

## Getting Started

### 1. Clone and Install Dependencies

This project uses the fast, modern `uv` package manager.

```bash
# Clone the repository
git clone https://github.com/djmahe4/whisper-wiki.git
cd whisper-wiki

# Install dependencies (default SQLite vector index)
uv sync

# Install with optional ChromaDB vector index support
uv sync --extra chroma
```

### 2. Install System Audio Dependencies

#### macOS
```bash
brew install ffmpeg portaudio opus
```

#### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libasound2-dev portaudio19-dev libopus-dev
```

#### Windows
Ensure `ffmpeg` is added to your system environment variables. `pyaudio` and `sounddevice` wheels are installed automatically via `uv`.

### 3. Configure the Environment

Copy the example configuration file:
```bash
cp .env.example .env
```

Open `.env` and fill in your keys:
- **`GEMMA_26B_API_KEY`**: API key for the Gemma-4 26B instance (e.g. via OpenRouter/DeepInfra).
- **`GEMMA_31B_API_KEY`**: API key for the Gemma-4 31B instance.
- **`GEMINI_API_KEY_1`** (Optionally 2 and 3): Up to 3 Gemini API keys used for rotation.

### 4. Running the System

```bash
# Capture audio from your mailbox or microphone
uv run whisper-wiki --source mic

# Capture audio from a Discord voice channel (requires DISCORD_BOT_TOKEN)
uv run whisper-wiki --source discord
```

Once running, open **[http://localhost:8000](http://localhost:8000)** in your web browser.

---

## Architecture Overview

### Project Directory Structure

```
whisper-wiki/
├── .agents/                   # Custom agent workflows & prompt templates
│   └── skills/
│       ├── whisper-wiki-dev/
│       ├── whisper-wiki-codegen/
│       ├── whisper-wiki-debug/
│       └── whisper-wiki-arch/
├── src/
│   └── whisper_wiki/
│       ├── __init__.py
│       ├── main.py            # App orchestrator & CLI entry point
│       ├── config.py          # Type-safe configuration settings
│       ├── audio/
│       │   ├── base.py        # Abstract AudioSource interface
│       │   ├── microphone.py  # System mic input (sounddevice)
│       │   └── discord_source.py # Discord bot voice sink (py-cord)
│       ├── transcription/
│       │   ├── vad.py         # webrtcvad voice segmentation (Python 3.12 patch)
│       │   └── whisper_engine.py # faster-whisper interface
│       ├── agents/
│       │   ├── rate_limiter.py # Multi-key rotating rate limiter
│       │   ├── agent1_light.py # Entities & metadata (Gemma 26B)
│       │   ├── agent2_wiki.py  # Wiki updates & markdown logic (Gemma 31B)
│       │   ├── agent3_search.py # Grounded Search (Gemini Flash-Lite)
│       │   └── supervisor.py   # Pipeline router & context manager
│       ├── wiki/
│       │   ├── models.py      # SQLite tables (SQLModel)
│       │   ├── vector_index.py # SQLiteVectorIndex & ChromaVectorIndex
│       │   └── store.py       # SQL database client + FTS5 + Hybrid RRF
│       └── hitl/
│           ├── app.py         # FastAPI instance factory
│           ├── routes.py      # REST endpoints (wiki, corrections, search)
│           ├── ws.py          # Delayed subtitle broadcaster
│           └── static/
│               └── index.html # Live web UI
├── tests/                     # Unit & integration tests
├── Dockerfile                 # Multi-stage GPU/CPU deployment container
├── pyproject.toml             # uv dependencies manifest
└── README.md
```

### Data Flow Diagram

```
[Audio In] ──► [VAD (webrtcvad)] ──► [Speech Segment (16kHz)]
                                              │
                                              ▼
                                    [Whisper Engine]
                                              │
                                              ▼
                                    [Transcript Segment]
                                              │
                     ┌────────────────────────┴────────────────────────┐
                     ▼                                                 ▼
            [FastAPI WebSockets]                            [Agent 1: Gemma 26B]
             (Delay Offset 15s)                             (Entity/Novelty check)
                     │                                                 │
                     ▼                                     ┌───────────┴───────────┐
              [HITL Dashboard]                             ▼                       ▼
            (Human edit text)                    [Agent 3: Gemini]       [Agent 2: Gemma 31B]
                     │                          (Google Grounding)       (Wiki Markdown decision)
                     │                                     │                       │
                     ▼                                     └───────────┬───────────┘
              [Save Database]                                          ▼
                     ▲                                            [WikiStore]
                     └────────────────────────────────────── (SQLite/FTS5 + Vectors)
```

---

## Environment Variables Reference

### Required

| Variable | Description | Example |
| :--- | :--- | :--- |
| `GEMMA_26B_API_KEY` | API key for the Gemma-4 26B model | `sk-...` |
| `GEMMA_31B_API_KEY` | API key for the Gemma-4 31B model | `sk-...` |
| `GEMINI_API_KEY_1` | Primary Gemini API key | `AIzaSy...` |

### Optional

| Variable | Description | Default |
| :--- | :--- | :--- |
| `GEMINI_API_KEY_2` | Secondary Gemini key for rotation | `""` |
| `GEMINI_API_KEY_3` | Tertiary Gemini key for rotation | `""` |
| `DISCORD_BOT_TOKEN` | Token for Discord bot voice access | `""` |
| `WHISPER_MODEL_SIZE` | Model size for faster-whisper | `medium` |
| `WHISPER_DEVICE` | Inference device: `cpu` \| `cuda` \| `auto` | `cpu` |
| `WHISPER_COMPUTE_TYPE`| Compute quantization level | `int8` |
| `AUDIO_SOURCE` | Initial input source: `mic` \| `discord` | `mic` |
| `HITL_DELAY_OFFSET` | Subtitle WebSocket delay (seconds) | `15` |
| `WIKI_DB_PATH` | Database file path | `./wiki.db` |
| `CHROMA_ENABLED` | Whether to use ChromaDB vector store | `false` |
| `CHROMA_PERSIST_DIR` | Folder for ChromaDB persistence | `./chroma_db` |

---

## CLI Reference

The CLI is registered as `whisper-wiki`. You can run commands using `uv run`:

| Command | Description |
| :--- | :--- |
| `uv run whisper-wiki --source mic` | Runs pipeline starting with microphone recording. |
| `uv run whisper-wiki --source discord` | Runs pipeline starting with the Discord Bot client. |
| `uv run pytest tests/ -v` | Executes the complete test suite. |

---

## Testing

The test suite runs with mock configurations, verifying transcription VAD segments, token rate limiting, and hybrid database retrieval:

```bash
uv run pytest -o pythonpath=src -v
```

---

## Production Deployment

### 1. Docker Build

Build the optimized container image with embedded FFmpeg and PortAudio:

```bash
docker build -t whisper-wiki .
```

### 2. Docker Run

Run the image, passing your configuration file and mounting directories for persistent SQLite databases and server logs:

```bash
docker run -d \
  --name whisper-wiki \
  --env-file .env \
  -p 8000:8000 \
  -v $(pwd)/wiki.db:/app/wiki.db \
  -v $(pwd)/logs:/app/logs \
  whisper-wiki
```

---

## Troubleshooting

### VAD import failures (`pkg_resources`)
This project runs a runtime monkeypatch shim to resolve compatibility issues where `webrtcvad` expects `setuptools` to be available. Ensure you are running dependencies via `uv run` so the correct standard library components are loaded.

### sounddevice query errors
Verify that you have at least one audio input device enabled:
```bash
uv run python -c "import sounddevice as sd; print(sd.query_devices())"
```
Ensure `portaudio` is installed on your operating system.