"""
tests/integration/test_wake_word_pipeline.py — Integration test connecting
audio I/O ring buffer to wake word detection.

WHY INTEGRATION TESTS?
----------------------
Unit tests verify individual pieces. Integration tests verify that pieces
work together. This test:
  1. Creates a RingBuffer (same one AudioIO uses)
  2. Puts AudioSegment objects into it (as the mic callback would)
  3. Pops them out and feeds them to WakeWordDetector
  4. Verifies the callback fires end-to-end

No real microphone or model file is needed here — we mock the openWakeWord
model but use the real RingBuffer and real AudioSegment objects.

Run with: pytest tests/integration/test_wake_word_pipeline.py -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from incabin_assistant.audio_io import AudioSegment, RingBuffer
from incabin_assistant.wake_word import WakeWordDetector


def test_ring_buffer_to_wake_word_flow() -> None:
    """
    End-to-end data flow: RingBuffer → WakeWordDetector → callback.

    This simulates what happens in production:
      1. Mic callback puts AudioSegment into RingBuffer
      2. Pipeline thread pops from RingBuffer
      3. Pipeline thread calls detector.process(segment)
      4. Detector fires callback on wake word
    """
    # Setup: real RingBuffer (same class AudioIO uses)
    ring_buffer = RingBuffer(maxlen=100)

    # Setup: WakeWordDetector with mocked model
    detector = WakeWordDetector.__new__(WakeWordDetector)
    detector.sample_rate = 16000
    detector.cooldown_seconds = 0.1
    detector.threshold = 0.5
    detector._last_detection_time = 0.0
    detector._callback = None
    detector.model_path = Path("/fake/hey_incabin.onnx")
    detector._model = MagicMock()

    detections = []

    def on_wake_word(event) -> None:
        detections.append(event)

    detector.set_callback(on_wake_word)

    # Simulate mic callback putting segments into the ring buffer
    segment = AudioSegment(
        samples=np.full(480, 0.8, dtype=np.float32),
        timestamp_ms=1000.0,
        sample_rate=16000,
    )
    ring_buffer.put(segment)

    # Pipeline thread pops and processes
    popped = ring_buffer.get(timeout=1.0)
    assert popped is not None

    detector._model.predict.return_value = {"hey_incabin": 0.9}
    result = detector.process(popped)

    assert result is not None
    assert result.keyword == "hey_incabin"
    assert len(detections) == 1
    assert detections[0] is result


def test_ring_buffer_thread_safety() -> None:
    """
    Verify RingBuffer handles concurrent put/get without corruption.
    This is critical because the mic callback (producer) and pipeline
    (consumer) run on different threads.
    """
    import threading

    ring_buffer = RingBuffer(maxlen=1000)
    errors = []

    def producer() -> None:
        for i in range(100):
            seg = AudioSegment(
                samples=np.full(480, float(i) / 100.0, dtype=np.float32),
                timestamp_ms=float(i * 10),
                sample_rate=16000,
            )
            ring_buffer.put(seg)

    def consumer() -> None:
        for _ in range(100):
            seg = ring_buffer.get(timeout=5.0)
            if seg is None:
                errors.append("consumer got None unexpectedly")

    t1 = threading.Thread(target=producer)
    t2 = threading.Thread(target=consumer)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(errors) == 0, f"Thread safety errors: {errors}"
    assert len(ring_buffer) == 0  # all produced items were consumed
