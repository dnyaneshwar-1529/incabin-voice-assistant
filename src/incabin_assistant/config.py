"""
incabin_assistant.config — Central configuration for the voice assistant.

WHY A CONFIG MODULE?
--------------------
In production-grade systems, configuration is separated from code so you can
change thresholds, model paths, or sample rates without editing logic.
We use pydantic BaseSettings because:
  1. It validates values at load time (fail fast if a path is missing).
  2. It reads environment variables (Docker-friendly: `INCABIN_SAMPLE_RATE=16000`).
  3. It has a `.env` fallback for local development.
  4. Type hints make the config self-documenting.

PYTHON CONCEPTS TAUGHT HERE:
    - pathlib.Path (modern path handling, replaces os.path)
    - pydantic.BaseSettings (validated, env-aware configuration)
    - dataclasses (simple structured data with type hints)
    - typing.List, Optional, Dict (static type hints for IDEs & mypy)
    - Field() with validation constraints (ge=, le=, etc.)
"""

from __future__ import annotations  # enables \| union syntax on Python 3.10+

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic.config import ConfigDict
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Audio constants
# ---------------------------------------------------------------------------
# 16 kHz is the standard sample rate for speech recognition models
# (Whisper, Vosk, silero-vad all expect 16 kHz mono).
# Mono (1 channel) because automotive voice pipelines don't need stereo.
SAMPLE_RATE = 16000
CHANNELS = 1
# 16-bit PCM = int16. Two bytes per sample. Standard for telephony/voice.
SAMPLE_WIDTH = 2  # bytes
# Frame duration for streaming: 30 ms is a common VAD/ASR window.
# 30 ms at 16 kHz = 16000 * 0.030 = 480 samples per frame.
FRAME_DURATION_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # 480
# Ring buffer holds ~2 seconds of audio (enough for wake-word lookback)
RING_BUFFER_SECONDS = 2
RING_BUFFER_MAX_FRAMES = int(SAMPLE_RATE / FRAME_SAMPLES * RING_BUFFER_SECONDS)


@dataclass(frozen=True)
class AudioConfig:
    """
    Immutable audio hardware config.
    frozen=True means instances cannot be modified after creation —
    prevents accidental bugs where one stage changes sample rate mid-pipeline.
    """
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    sample_width: int = SAMPLE_WIDTH
    frame_duration_ms: int = FRAME_DURATION_MS
    frame_samples: int = FRAME_SAMPLES


@dataclass(frozen=True)
class ModelPaths:
    """Locations of quantized model files. Populated by download_models.sh."""
    wake_word: Path
    vad: Path
    asr_tiny: Path
    asr_base: Path
    tts: Path


class Settings(BaseSettings):
    """
    Application settings loaded from environment + .env file.

    Why pydantic instead of a plain dict or os.environ?
    - Type coercion: "16000" (string from env) -> 16000 (int) automatically.
    - Validation: if you set INCABIN_VAD_THRESHOLD=999, pydantic rejects it
      because we defined le=1.0 (must be <= 1.0).
    - .env support: copy .env.example to .env for local overrides.
    - IDE autocomplete: your editor knows INCABIN_SAMPLE_RATE exists.
    """

    # --- Paths ---
    models_dir: Path = Field(default=Path("models"), description="Directory containing quantized models")
    data_dir: Path = Field(default=Path("data"), description="Directory containing noise/utterance fixtures")

    # --- Audio ---
    sample_rate: int = Field(default=SAMPLE_RATE, ge=8000, le=48000)
    channels: int = Field(default=CHANNELS, ge=1, le=2)
    frame_duration_ms: int = Field(default=FRAME_DURATION_MS, ge=10, le=100)

    # --- Wake Word ---
    wake_word_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Confidence threshold above which wake word is triggered"
    )
    wake_word_model: str = Field(default="hey_incabin.onnx")

    # --- VAD ---
    vad_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="silero-vad speech probability threshold"
    )
    vad_model: str = Field(default="silero_vad.onnx")

    # --- ASR ---
    asr_model_size: str = Field(
        default="tiny",
        description="whisper.cpp model size: tiny or base",
    )
    asr_quantization: str = Field(
        default="q8_0",
        description="Quantization level: q8_0 (near FP32, larger) or q4_0 (smaller, faster)",
    )
    asr_beam_size: int = Field(default=1, ge=1, le=5, description="Beam search width (1 = greedy, fastest)")

    # --- Intent ---
    intent_confidence_threshold: float = Field(
        default=0.7, ge=0.0, le=1.0,
        description="Minimum confidence to accept a rule-based intent match"
    )

    # --- TTS ---
    tts_model: str = Field(default="en_US-lessac-medium.onnx")
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)

    # --- Pipeline ---
    enable_barge_in: bool = Field(default=False, description="Allow user to interrupt TTS (stretch feature)")
    e2e_latency_target_ms: int = Field(default=1500, description="Target end-to-end latency in milliseconds")

    model_config = ConfigDict(
        env_prefix="INCABIN_",   # only INCABIN_* env vars are read
        env_file=".env",         # local overrides
        env_file_encoding="utf-8",
    )

    @field_validator("asr_model_size")
    def _validate_model_size(cls, v: str) -> str:
        allowed = {"tiny", "base"}
        if v not in allowed:
            raise ValueError(f"asr_model_size must be one of {allowed}, got {v!r}")
        return v

    @field_validator("asr_quantization")
    def _validate_quantization(cls, v: str) -> str:
        allowed = {"q8_0", "q4_0", "q5_0", "fp32"}
        if v not in allowed:
            raise ValueError(f"asr_quantization must be one of {allowed}, got {v!r}")
        return v


# ---------------------------------------------------------------------------
# Singleton instance
# ---------------------------------------------------------------------------
# We instantiate once at import time. Modules import `settings` and read
# settings.sample_rate, etc. This avoids passing config through every function.
settings = Settings()

# Convenience: resolved model paths (populated after download_models.sh runs)
def model_paths() -> ModelPaths:
    """
    Build ModelPaths from settings.models_dir.
    We use a function rather than a module-level constant so it respects
    any runtime changes to settings.models_dir (e.g. Docker mount).
    """
    base = settings.models_dir.resolve()
    return ModelPaths(
        wake_word=base / "wake_word" / settings.wake_word_model,
        vad=base / "vad" / settings.vad_model,
        asr_tiny=base / "asr" / f"ggml-tiny.en-{settings.asr_quantization}.bin",
        asr_base=base / "asr" / f"ggml-base.en-{settings.asr_quantization}.bin",
        tts=base / "tts" / settings.tts_model,
    )
