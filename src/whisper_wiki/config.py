"""
Configuration via pydantic-settings.
All values can be overridden with environment variables or a .env file.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Gemma API keys (google-genai SDK) ──────────────────────────────────
    gemma_26b_api_key: str = Field(default="", description="API key for gemma-4-26b-a4b-it")
    gemma_31b_api_key: str = Field(default="", description="API key for gemma-4-31b-it")

    # ── Gemini API keys (up to 3 for rotation) ─────────────────────────────
    gemini_api_key_1: str = Field(default="", description="Primary Gemini API key")
    gemini_api_key_2: str = Field(default="", description="Secondary Gemini API key")
    gemini_api_key_3: str = Field(default="", description="Tertiary Gemini API key")

    @property
    def gemini_api_keys(self) -> list[str]:
        """Return all non-empty Gemini API keys."""
        return [k for k in [self.gemini_api_key_1, self.gemini_api_key_2, self.gemini_api_key_3] if k]

    # ── Discord ────────────────────────────────────────────────────────────
    discord_bot_token: str = Field(default="", description="Discord bot token")

    # ── Whisper ────────────────────────────────────────────────────────────
    whisper_model_size: str = Field(default="medium", description="Whisper model size")
    whisper_device: str = Field(default="cpu", description="Device: cpu | cuda | auto")
    whisper_compute_type: str = Field(default="int8", description="CTranslate2 compute type")

    @field_validator("whisper_device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "auto"}
        if v not in allowed:
            raise ValueError(f"whisper_device must be one of {allowed}")
        return v

    @field_validator("whisper_model_size")
    @classmethod
    def validate_model_size(cls, v: str) -> str:
        allowed = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}
        if v not in allowed:
            raise ValueError(f"whisper_model_size must be one of {allowed}")
        return v

    # ── Audio ──────────────────────────────────────────────────────────────
    audio_source: str = Field(default="mic", description="Source: mic | discord")
    audio_device_index: int = Field(default=-1, description="PyAudio device index (-1 = default)")
    vad_aggressiveness: int = Field(default=2, description="VAD aggressiveness 0–3")

    @field_validator("vad_aggressiveness")
    @classmethod
    def validate_vad(cls, v: int) -> int:
        if v not in range(4):
            raise ValueError("vad_aggressiveness must be 0–3")
        return v

    # ── Rate limits ────────────────────────────────────────────────────────
    gemma_rpd_limit: int = Field(default=1500, description="Gemma daily request limit")
    gemini_rpm_limit: int = Field(default=15, description="Gemini requests per minute")
    gemini_rpd_limit: int = Field(default=500, description="Gemini requests per day")
    gemini_tpm_limit: int = Field(default=250_000, description="Gemini tokens per minute")

    # ── Wiki / Storage ─────────────────────────────────────────────────────
    wiki_db_path: str = Field(default="./wiki.db", description="SQLite database path")
    chroma_enabled: bool = Field(default=False, description="Enable ChromaDB vector index")
    chroma_persist_dir: str = Field(default="./chroma_db", description="ChromaDB persist directory")
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", description="Sentence-transformers model"
    )

    # ── HITL Dashboard ─────────────────────────────────────────────────────
    hitl_host: str = Field(default="0.0.0.0", description="FastAPI bind host")
    hitl_port: int = Field(default=8000, description="FastAPI port")
    hitl_delay_offset: int = Field(
        default=15, ge=0, le=60, description="Subtitle delay in seconds (0–60)"
    )

    # ── Application ────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Loguru log level")
    log_file: str = Field(default="./logs/app.log", description="Log file path")


# Singleton settings instance
settings = Settings()
