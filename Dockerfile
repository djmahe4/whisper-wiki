FROM python:3.11-slim

# System dependencies: ffmpeg for audio conversion, libopus for Discord Opus
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libopus0 \
    libopus-dev \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_SYSTEM_PYTHON=1

WORKDIR /app

# Copy project files
COPY pyproject.toml ./
COPY src/ ./src/

# Install dependencies (no dev extras)
RUN uv sync --no-dev

# Create directories for persistent data
RUN mkdir -p /app/logs /app/chroma_db

# Default environment (override with --env-file or -e flags)
ENV WHISPER_DEVICE=cpu \
    WHISPER_MODEL_SIZE=medium \
    WHISPER_COMPUTE_TYPE=int8 \
    HITL_HOST=0.0.0.0 \
    HITL_PORT=8000 \
    AUDIO_SOURCE=mic \
    LOG_LEVEL=INFO \
    WIKI_DB_PATH=/app/wiki.db \
    LOG_FILE=/app/logs/app.log

EXPOSE 8000

# Mount these for persistence:
#   -v $(pwd)/wiki.db:/app/wiki.db
#   -v $(pwd)/logs:/app/logs
VOLUME ["/app/wiki.db", "/app/logs", "/app/chroma_db"]

CMD ["uv", "run", "whisper-wiki", "--source", "mic"]
