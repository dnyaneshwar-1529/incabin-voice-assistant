"""
incabin_assistant.wake_word — Wake word detection with openWakeWord.

WHY THIS MODULE EXISTS
----------------------
The wake word detector is the "always-listening" front door of the pipeline.
It runs continuously on the microphone stream, consuming minimal CPU, and
only wakes up the heavier VAD/ASR stages when it hears the trigger phrase
(e.g. "Hey Incabin").

Design decisions:
  1. Separate from VAD/ASR: Wake word models are tiny (hundreds of KB) and
     can run continuously. VAD+ASR are heavy (hundreds of MB) and should
     only run when needed — this saves CPU and RAM on embedded targets.
  2. Callback-based: When wake word is detected, we fire a callback rather
     than returning and blocking. This keeps the audio capture thread
     responsive and decouples detection from downstream processing.
  3. Threshold configurable: Different environments need different
     sensitivity (car noise vs quiet room).
  4. Cooldown period: Prevents multiple detections from a single utterance
     (e.g. "Hey Incabin... Hey Incabin" said quickly should count once).
  5. Real audio only: No simulation mode. You must have a microphone and
     a model file. This forces you to deal with real hardware constraints
     from day one.

PYTHON CONCEPTS TAUGHT HERE:
    - Class-based ML model wrapper: load the model once in __init__(),
      call predict() many times. Avoids reloading weights per frame.
    - Callback pattern: event-driven architecture — the detector doesn't
      know what happens after detection; the pipeline decides.
    - Time-based cooldown: using time.monotonic() (not time.time()) so
      system clock changes don't break the cooldown.
    - Logging instead of print(): production-grade observability with
      configurable log levels (DEBUG, INFO, WARNING, ERROR).
    - Type hints with Optional and Union types.
    - Pathlib for model path handling.
    - Defensive programming: check model availability before use.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import openwakeword

from .config import settings
from .audio_io import AudioSegment

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WakeWordEvent:
    """
    Immutable event emitted when the wake word is detected.

    Attributes:
        keyword:        The wake word phrase that matched (e.g. "hey_incabin").
        confidence:     Model confidence score [0.0, 1.0].
        timestamp_ms:   Monotonic clock timestamp when detection occurred.
    """
    keyword: str
    confidence: float
    timestamp_ms: float


class WakeWordDetector:
    """
    Wraps openWakeWord for offline wake word detection.

    The detector consumes AudioSegment objects (from the ring buffer) and
    runs openWakeWord inference on each one. When confidence exceeds the
    threshold, it emits a WakeWordEvent via the registered callback.

    Args:
        model_path:        Path to the .onnx wake word model file. If None,
                           uses settings.wake_word_model from settings.models_dir.
        threshold:         Confidence threshold [0.0, 1.0]. Detections above
                           this value trigger the callback.
        cooldown_seconds:  Minimum seconds between detections. Prevents
                           duplicate triggers from one utterance.
        sample_rate:       Expected audio sample rate (must match model,
                           typically 16000 Hz).

    Raises:
        RuntimeError:  If openWakeWord is not installed.
        FileNotFoundError: If the model file does not exist.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        threshold: float | None = None,
        cooldown_seconds: float = 1.0,
        sample_rate: int = settings.sample_rate,
    ) -> None:
        self.sample_rate = sample_rate
        self.cooldown_seconds = cooldown_seconds
        self.threshold = (
            threshold if threshold is not None else settings.wake_word_threshold
        )
        self._last_detection_time: float = 0.0
        self._callback: Optional[Callable[[WakeWordEvent], None]] = None

        # Resolve model path
        if model_path is None:
            model_path = settings.models_dir / "wake_word" / settings.wake_word_model
        self.model_path = Path(model_path)

        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """
        Load the openWakeWord model from disk.

        Raises:
            RuntimeError: If openWakeWord is not installed.
            FileNotFoundError: If the model file is missing.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Wake word model not found: {self.model_path}\n"
                f"Run scripts/download_models.sh to fetch pre-trained models."
            )

        logger.info(f"[wake_word] Loading model from {self.model_path}")

        # openWakeWord Model API: pass list of .onnx model paths.
        # It returns an object with a .predict(samples) method that yields
        # a dict of {model_name: confidence_score}.
        self._model = openwakeword.Model(
            wakeword_models=[str(self.model_path)],
            inference_framework="onnx",
        )

        logger.info("[wake_word] Model loaded successfully")

    # ------------------------------------------------------------------
    # Cooldown check
    # ------------------------------------------------------------------
    def _in_cooldown(self) -> bool:
        """
        Returns True if we are still within the cooldown window after the
        last detection. Uses time.monotonic() which is immune to system
        clock adjustments (NTP, user changing time, etc.).
        """
        elapsed = time.monotonic() - self._last_detection_time
        return elapsed < self.cooldown_seconds

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    def process(self, segment: AudioSegment) -> Optional[WakeWordEvent]:
        """
        Process one audio segment and check for wake word.

        Args:
            segment: AudioSegment from the ring buffer (float32, mono,
                     sample_rate should match self.sample_rate).

        Returns:
            WakeWordEvent if wake word detected and not in cooldown,
            otherwise None.
        """
        if self._model is None:
            raise RuntimeError(
                "Wake word model not loaded. _load_model() must succeed "
                "during __init__()."
            )

        # openWakeWord expects audio as int16 numpy array.
        # Our AudioSegment.samples is float32 in [-1.0, 1.0].
        # Convert to int16 for openWakeWord (it expects raw PCM).
        samples_int16 = (np.clip(segment.samples, -1.0, 1.0) * 32767).astype(np.int16)

        # Run inference. openWakeWord processes the audio and returns
        # confidence scores for each loaded model.
        try:
            predictions: dict[str, float] = self._model.predict(samples_int16)
        except Exception as exc:
            logger.exception(f"[wake_word] Inference failed: {exc}")
            return None

        # Check each model's confidence against our threshold
        for keyword, confidence in predictions.items():
            if confidence >= self.threshold and not self._in_cooldown():
                event = WakeWordEvent(
                    keyword=keyword,
                    confidence=confidence,
                    timestamp_ms=time.monotonic() * 1000.0,
                )
                self._last_detection_time = time.monotonic()
                logger.info(
                    f"[wake_word] DETECTED '{keyword}' "
                    f"(confidence={confidence:.3f})"
                )
                self._fire_callback(event)
                return event

        return None

    # ------------------------------------------------------------------
    # Callback management
    # ------------------------------------------------------------------
    def set_callback(self, callback: Callable[[WakeWordEvent], None]) -> None:
        """
        Register a callback to fire on wake word detection.

        The callback receives a WakeWordEvent. The detector does not block
        waiting for the callback to return — it fires and continues.
        This keeps the audio processing thread from being stalled by
        slow downstream logic.
        """
        self._callback = callback

    def _fire_callback(self, event: WakeWordEvent) -> None:
        """Invoke the registered callback, catching exceptions so one
        bad callback doesn't kill the audio thread."""
        if self._callback is not None:
            try:
                self._callback(event)
            except Exception as exc:
                logger.exception(
                    f"[wake_word] Callback raised exception: {exc}"
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_loaded(self) -> bool:
        """True if a real model is loaded."""
        return self._model is not None

    def reset_cooldown(self) -> None:
        """Reset the cooldown timer. Useful when the pipeline is manually
        reset (e.g. user presses a button to restart listening)."""
        self._last_detection_time = 0.0
