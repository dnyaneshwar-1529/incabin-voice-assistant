"""
tests/unit/test_wake_word.py — Unit tests for WakeWordDetector.

WHY TEST THE WAKE WORD DETECTOR?
--------------------------------
The wake word detector is the gatekeeper of the entire pipeline. If it has
bugs:
  - False negatives: user says "Hey Incabin" and nothing happens (broken UX)
  - False positives: pipeline wakes on random noise (wastes CPU, annoying)

We test the detector logic WITHOUT a real model file by mocking
openWakeWord's .predict() method. This teaches you:
  - Dependency injection / mocking (how to test ML code without the model)
  - Cooldown, threshold, and callback logic in isolation
  - Why fail-fast is better than silent degradation

These are pure unit tests — no microphone, no real model needed.
Run with: pytest tests/unit/test_wake_word.py -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from incabin_assistant.wake_word import WakeWordDetector, WakeWordEvent
from incabin_assistant.audio_io import AudioSegment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def silent_segment() -> AudioSegment:
    """A segment of pure silence (RMS ≈ 0)."""
    return AudioSegment(
        samples=np.zeros(480, dtype=np.float32),
        timestamp_ms=1000.0,
        sample_rate=16000,
    )


@pytest.fixture
def loud_segment() -> AudioSegment:
    """A segment of loud audio (RMS ≈ 0.8, simulates speech)."""
    return AudioSegment(
        samples=np.full(480, 0.8, dtype=np.float32),
        timestamp_ms=2000.0,
        sample_rate=16000,
    )


@pytest.fixture
def mock_detector(monkeypatch: pytest.MonkeyPatch) -> WakeWordDetector:
    """
    Create a WakeWordDetector with a mocked openWakeWord model.

    We monkeypatch _load_model so it doesn't try to read a real .onnx file,
    and set _model to a MagicMock whose .predict() returns controllable
    confidence scores. This lets us test detection logic without downloading
    any model files.
    """
    detector = WakeWordDetector.__new__(WakeWordDetector)
    detector.sample_rate = 16000
    detector.cooldown_seconds = 1.0
    detector.threshold = 0.5
    detector._last_detection_time = 0.0
    detector._callback = None
    detector.model_path = Path("/fake/hey_incabin.onnx")
    detector._model = MagicMock()
    return detector


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_missing_model_raises_file_not_found() -> None:
    """
    Without a real model file, __init__ should raise FileNotFoundError.
    Fail fast — better to crash at startup than silently fail in production.
    """
    with pytest.raises(FileNotFoundError):
        WakeWordDetector(model_path="/nonexistent/hey_incabin.onnx")


def test_cooldown_prevents_duplicate_detections(mock_detector, loud_segment) -> None:
    """
    After a detection, the cooldown window should suppress further
    detections even if loud audio continues.
    """
    detector = mock_detector
    detections = []

    def callback(event: WakeWordEvent) -> None:
        detections.append(event)

    detector.set_callback(callback)

    # First call: mock returns high confidence → detection
    detector._model.predict.return_value = {"hey_incabin": 0.9}
    result1 = detector.process(loud_segment)
    assert result1 is not None
    assert len(detections) == 1

    # Immediate second call → suppressed by cooldown (1.0 second)
    detector._model.predict.return_value = {"hey_incabin": 0.9}
    result2 = detector.process(loud_segment)
    assert result2 is None
    assert len(detections) == 1


def test_threshold_filters_low_confidence(mock_detector, loud_segment) -> None:
    """
    If confidence is below threshold, no detection should fire.
    """
    detector = mock_detector
    detections = []

    def callback(event: WakeWordEvent) -> None:
        detections.append(event)

    detector.set_callback(callback)

    # Confidence 0.3 < threshold 0.5 → no detection
    detector._model.predict.return_value = {"hey_incabin": 0.3}
    result = detector.process(loud_segment)
    assert result is None
    assert len(detections) == 0


def test_callback_fires_on_detection(mock_detector, loud_segment) -> None:
    """
    When confidence >= threshold and not in cooldown, the callback
    should fire with a WakeWordEvent.
    """
    detector = mock_detector
    received = []

    def callback(event: WakeWordEvent) -> None:
        received.append(event)

    detector.set_callback(callback)

    detector._model.predict.return_value = {"hey_incabin": 0.95}
    result = detector.process(loud_segment)

    assert result is not None
    assert isinstance(result, WakeWordEvent)
    assert result.keyword == "hey_incabin"
    assert result.confidence == 0.95
    assert len(received) == 1
    assert received[0] is result  # same object passed to callback


def test_callback_exception_does_not_crash_detector(mock_detector, loud_segment) -> None:
    """
    If the user's callback raises an exception, the detector should catch it
    and keep running — one bad callback shouldn't kill the audio thread.
    """
    detector = mock_detector
    call_count = 0

    def bad_callback(event: WakeWordEvent) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("callback boom")

    detector.set_callback(bad_callback)

    detector._model.predict.return_value = {"hey_incabin": 0.9}
    result = detector.process(loud_segment)

    # Detector still returned the event even though callback raised
    assert result is not None
    assert call_count == 1  # callback was invoked once

    # Detector is still usable after callback exception
    detector.reset_cooldown()
    detector._model.predict.return_value = {"hey_incabin": 0.9}
    result2 = detector.process(loud_segment)
    assert result2 is not None
    assert call_count == 2  # callback invoked again


def test_wake_word_event_is_immutable() -> None:
    """
    WakeWordEvent is a frozen dataclass — attributes cannot be changed
    after creation. Prevents downstream stages from mutating the event.
    """
    event = WakeWordEvent(
        keyword="hey_incabin",
        confidence=0.9,
        timestamp_ms=1234.5,
    )
    with pytest.raises(AttributeError):
        event.confidence = 0.5  # frozen dataclass


def test_reset_cooldown_allows_redetection(mock_detector, loud_segment) -> None:
    """
    reset_cooldown() should allow immediate re-detection after a
    previous detection.
    """
    detector = mock_detector
    detections = []

    def callback(event: WakeWordEvent) -> None:
        detections.append(event)

    detector.set_callback(callback)

    detector._model.predict.return_value = {"hey_incabin": 0.9}

    assert detector.process(loud_segment) is not None
    assert len(detections) == 1

    # Without reset, cooldown suppresses (cooldown_seconds=1.0)
    assert detector.process(loud_segment) is None
    assert len(detections) == 1

    # With reset, detection works again immediately
    detector.reset_cooldown()
    assert detector.process(loud_segment) is not None
    assert len(detections) == 2


def test_multiple_keywords_returns_first_match(mock_detector, loud_segment) -> None:
    """
    If multiple models are loaded and multiple exceed threshold,
    we return the first one that passes (dict iteration order).
    """
    detector = mock_detector
    detector._model.predict.return_value = {
        "hey_incabin": 0.4,  # below threshold
        "alexa": 0.8,        # above threshold
    }
    result = detector.process(loud_segment)
    assert result is not None
    assert result.keyword == "alexa"
    assert result.confidence == 0.8
