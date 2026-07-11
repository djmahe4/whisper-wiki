# System Architecture: Whisper Wiki Agent System

This document outlines the software architecture, execution loops, and module specifications of the Whisper Wiki Agent System.

---

## 1. Core Audio Pipeline

The following diagram illustrates how raw audio segments flow from the input interfaces (Microphone or Discord Voice channels) through Voice Activity Detection (VAD) and Whisper to produce timestamped transcription frames.

```mermaid
graph TD
    subgraph Audio Ingestion
        A1[MicrophoneSource<br>sounddevice] -- Stereo 44.1/48kHz --> B1(Mix to Mono)
        A2[DiscordSource<br>py-cord bot] -- Opus Packets 48kHz --> B2(Mix & Downsample /3)
        B1 & B2 -- 16kHz Mono float32 --> C[Audio Buffer Queue]
    end

    subgraph Transcription Layer
        C -- Async Stream --> D[VADProcessor<br>webrtcvad]
        D -- 30ms Frame chunks --> E{Speech detected?}
        E -- No --> F[Discard / Ring Buffer]
        E -- Yes --> G[Speech Buffer]
        G -- Silence padding timeout --> H[Speech Segment float32]
        H -- Thread Pool Executor --> I[WhisperEngine<br>faster-whisper medium]
        I -- Output --> J[TranscriptSegment]
    end
```

---

## 2. Agent Orchestration Pipeline

Transcript segments are routed through a 3-tier agent pipeline inside the `AgentSupervisor` class. This flow shows how segments are evaluated, when Google Search grounding is triggered, and how wiki entries are constructed.

```mermaid
graph TD
    TS[TranscriptSegment] --> A1[Agent 1: Gemma 26B<br>Light Reasoning]
    
    A1 --> A1Result{Needs deep processing?}
    
    A1Result -- Yes: entities / new terms --> A2[Agent 2: Gemma 31B<br>Deep Reasoning / Thinking Mode]
    A1Result -- No --> A2Skip[Skip Wiki Decision]
    
    A1 --> A1Terms{Has unfamiliar terms?}
    A1Terms -- Yes: list of terms --> A3[Agent 3: gemini-3.1-flash-lite<br>Grounded Search]
    A1Terms -- No --> A3Skip[Skip Search]

    A2 --> WDecision{WikiAction?}
    WDecision -- CREATE / UPDATE --> WS[WikiStore SQLite + VectorIndex]
    WDecision -- SKIP --> WDone[Done]

    A3 -- Grounded Definitions --> WS
```

---

## 3. Rate Limiting & Multi-Key Key Rotation

To ensure high-throughput execution under API quota limitations, the `RateLimiter` implements sliding windows for requests per minute (RPM) and tokens per minute (TPM), combined with selection sorting across up to 3 Gemini keys loaded from configuration.

### 3.1 Selection Flowchart
When a grounded search request is made, the `RateLimiter` selects the key with the lowest active RPM usage that still satisfies all quota bounds. If all keys are congested, it sleeps before retrying.

```mermaid
flowchart TD
    Start[Request acquire_gemini] --> LoadKeys[Read active Gemini keys from settings.gemini_api_keys]
    LoadKeys --> LoopStart[Examine key in available key list]
    LoopStart --> CheckRPM{Current RPM < 15?}
    CheckRPM -- No --> AddExhausted[Mark key as unavailable]
    CheckRPM -- Yes --> CheckRPD{Current RPD < 500?}
    CheckRPD -- No --> AddExhausted
    CheckRPD -- Yes --> CheckTPM{TPM + estimate < 250K?}
    CheckTPM -- No --> AddExhausted
    CheckTPM -- Yes --> AddAvailable[Add key to Available List]
    
    AddExhausted --> NextKey{More keys to inspect?}
    AddAvailable --> NextKey
    
    NextKey -- Yes --> LoopStart
    NextKey -- No --> CheckAvailable{Is Available List empty?}
    
    CheckAvailable -- Yes --> Cooldown[Sleep 5s & retry entire selection pass]
    Cooldown --> Start
    
    CheckAvailable -- No --> PickMinRPM[Sort Available List by current_rpm]
    PickMinRPM --> ReturnKey[Return key with minimum current_rpm]
```

---

## 4. Hybrid Wiki Search (BM25 + Vectors + RRF)

Retrieval query optimization is performed using reciprocal rank fusion (RRF) to merge structured text indexing (SQLite FTS5 BM25) and semantic vector embeddings (SentenceTransformers with SQLite/ChromaDB).

```mermaid
graph LR
    Query[User Query] --> Embed[SentenceTransformer]
    Query --> FTS5[SQLite FTS5 Match]
    
    Embed -- q_emb --> VecIndex[VectorIndex Interface]
    VecIndex --> SQLiteVec[SQLiteVectorIndex<br>Default]
    VecIndex --> ChromaVec[ChromaVectorIndex<br>Optional extra]

    FTS5 -- BM25 Rank --> RRF[Reciprocal Rank Fusion<br>RRF]
    SQLiteVec & ChromaVec -- Cosine similarity rank --> RRF
    
    RRF --> Results[Top K Joined Entries]
```

---

## 4.5 Human-in-the-Loop (HITL) Subtitle Correction Flow

To prevent raw speech transcription errors from immediately propagating to the downstream Agent 2 wiki update database tasks, the server implements an offset delay loop via `FastAPI` WebSockets and a background task worker.

```mermaid
sequenceDiagram
    participant Pipe as Pipeline Loop
    participant Queue as WS Segment Queue
    participant Worker as WS Broadcast Worker
    participant DB as SQLite DB
    participant WS as WebSocket Clients (UI)

    Pipe->>DB: save_segment() (Immediately)
    Pipe->>Queue: enqueue_segment()
    activate Queue
    Queue-->>Worker: Dequeue segment
    deactivate Queue
    
    activate Worker
    Note over Worker: Wait HITL_DELAY_OFFSET<br>(e.g. 15 seconds)
    Worker->>WS: Broadcast transcript segment
    deactivate Worker
    
    Note over WS: User sees text in UI<br>Clicks "Correct"
    WS->>DB: POST /api/correct (Submit edit)
    Note over DB: Set is_corrected = 1<br>Set corrected_text = "..."
```

### 4.6 Operator Capabilities during the HITL Window
During the `HITL_DELAY_OFFSET` delay window (e.g. 15 seconds after a phrase is spoken):
1. **Live Verification**: The transcript segment is held in the browser's volatile UI list.
2. **Text Override**: The operator can click the **✏️ Correct** button to open an input area, freeze the segment, type modifications (fixing spelling, grammar, acronyms, or Whisper homophone transcription errors), and submit the correction.
3. **Failsafe DB Commit**: When submitted, the front-end sends a `POST /api/correct` payload. The database updates the entry row by setting `is_corrected = True` and mapping the original text to the `corrected_text` value for downstream processing and auditing.

---

## 5. Architectural Glossary & Details

### 5.1 Unfamiliar / New Terms
* **Definition**: Key phrases or specialized terminologies extracted by **Agent 1** (Gemma 26B) from transcript segments that are classified as "unknown" to the current wiki, or are specialized jargon (e.g., technical abbreviations, named entities, rare scientific concepts).
* **Grounding Loop**: Extracted terms are routed to **Agent 3** (gemini-3.1-flash-lite) which uses Google Search grounding to fetch authoritative definitions and source URLs, then automatically creates new entries in `WikiStore`.

### 5.2 API Key Configuration
The configuration loader (`config.py`) initializes up to **5 API keys** mapping to distinct roles:
1. **`GEMMA_26B_API_KEY`**: Authenticates requests to the Gemma-4 26B model endpoint (used by Agent 1).
2. **`GEMMA_31B_API_KEY`**: Authenticates requests to the Gemma-4 31B model endpoint (used by Agent 2).
3. **`GEMINI_API_KEY_1`**: The primary API key for gemini-3.1-flash-lite (used by Agent 3).
4. **`GEMINI_API_KEY_2`**: Optional secondary API key for Agent 3 key rotation.
5. **`GEMINI_API_KEY_3`**: Optional tertiary API key for Agent 3 key rotation.

### 5.3 Rate Limiting Details & Rotations
* **Gemma Models**: Both Agent 1 and Agent 2 requests are capped strictly at **1,500 Requests Per Day (RPD)**, with no limits on Requests Per Minute (RPM) or Tokens Per Minute (TPM).
* **Gemini Flash-Lite**:
  * Individual key limits: **15 RPM**, **500 RPD**, and **250,000 TPM**.
  * **Least-used key rotation**: The `RateLimiter` maintains sliding windows of timestamps (`rpm_window`) and used tokens (`tpm_window`) for each key. When a search is requested, the coordinator evaluates all keys and picks the one with the lowest usage that still has safety headroom.
  * **Midnight Reset**: The Requests Per Day (RPD) counters reset automatically at midnight Pacific Time (00:00 PT / 08:00 UTC).
