# Discord Bot Deployment & HITL Flow Guide

This document describes how to register, configure, and run the system as a Discord bot, along with how the Human-in-the-Loop (HITL) correction pipeline operates.

---

## 1. Discord Bot Setup & Registration

The application uses `py-cord` to join Discord voice channels, receive raw audio, decode it, and run the pipeline.

### Step 1: Create a Discord Application
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Click **New Application** and give it a name (e.g., `Whisper Wiki Bot`).
3. Under the **Bot** tab on the left menu:
   - Click **Add Bot**.
   - Copy the **Token** and save it (this is your `DISCORD_BOT_TOKEN`).
   - Enable the following **Privileged Gateway Intents**:
     - **Presence Intent**
     - **Server Members Intent**
     - **Message Content Intent** (Required to process command prefixes)

### Step 2: Generate Invite URL
1. Go to the **OAuth2** tab, then select the **URL Generator** sub-menu.
2. Select the `bot` scope.
3. Select the following **Bot Permissions**:
   - **Send Messages**
   - **Read Message History**
   - **Connect** (Voice)
   - **Speak** (Voice)
4. Copy the generated URL at the bottom and open it in a browser to invite the bot to your Discord server.

### Step 3: Run the Bot
Add the token to your `.env` file:
```env
DISCORD_BOT_TOKEN=your_copied_bot_token_here
```

Start the system with the Discord source flag:
```bash
uv run whisper-wiki --source discord
```

---

### Command Behaviors and Constraints

These commands only work in server text channels. **They do not work in Direct Messages (Private Chats).**

* **`!join`**:
  * **Behavior**: The bot joins the active voice channel of the user who typed the command. If the user moves to another voice channel and runs `!join` again, the bot moves with them.
  * **Constraint**: The user **must** be connected to a voice channel in the same server. If the user is not in a voice channel, the bot returns a warning: `❌ You must be in a voice channel.`
* **`!leave`**:
  * **Behavior**: Stop recording the stream, disconnect from the current voice channel, and clean up audio resources.
  * **Constraint**: Only works if the bot is currently connected to a voice channel in that server.
* **`!wiki`**:
  * **Behavior**: Responds with a text status message pointing to the dashboard (`http://localhost:8000`), letting users know their transcription wiki is building.

### Technical Audio Flow
```
Discord Server (Opus 48kHz Stereo)
       │ (User Speaks)
       ▼
[Opus Audio Packets]
       │ (Bot intercepts voice stream)
       ▼
[AudioData Decoded PCM (16-bit 48kHz Stereo)]
       │ (DiscordAudioSink.write)
       ▼
[Mix down channels to Mono]
       │
       ▼
[Resample: Downsample every 3rd index (16kHz Mono float32)]
       │
       ▼
[VAD / Transcription Engine]
```

---

## 3. Human-in-the-Loop (HITL) Subtitle Correction Flow

The HITL system introduces a configurable delay offset to allow real-time transcript verification and editing before content gets permanently written to the wiki database.

### The Pipeline Execution
```
          Audio Capture
               │
               ▼
      [Transcription Engine]
               │
               ▼
       [Transcript Segment]
               │
      ┌────────┴────────┐
      ▼ (Immediate)     ▼ (15-second offset delay)
[Save SQLite]     [FastAPI WebSocket Broadcast]
                        │
                        ▼
                 [Web Dashboard]
            (Subtitles display with ✏️ Edit)
                        │
                        ▼ (Operator types correction)
                [Submit Form]
                        │
                        ▼ (POST /api/correct)
               [Update SQLite]
          - sets is_corrected = 1
          - sets corrected_text = "..."
```

### Delay Offset Rationale
By default, the dashboard delays showing subtitles by **15 seconds** (`HITL_DELAY_OFFSET=15`). 
1. **Diarization/Timing Alignment**: Gives a buffer window matching human response time so operators can read the transcript as the audio finishes playing.
2. **Pre-Processing Protection**: Prevents raw, inaccurate voice-to-text hallucinations from polluting downstream deep-reasoning agent loops if corrections are submitted within the window.
3. **Training Audit Logging**: Both the raw `text` and `corrected_text` are preserved in the `transcript_segments` database table for subsequent fine-tuning or analysis.
