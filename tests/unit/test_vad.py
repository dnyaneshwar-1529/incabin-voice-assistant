"""
tests/unit/test_vad.py — Unit tests for VAD.

We mock onnxruntime.InferenceSession so we don't need the real model file.
You implement vad.py to make these tests pass.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from incabin_assistant.vad import VAD
from incabin_assistant.audio_io import AudioSegment


@pytest.fixture
def speech_segment() -> AudioSegment:
    return AudioSegment(
        samples=np.full(480, 0.5, dtype=np.float32),
        timestamp_ms=1000.0,
        sample_rate=16000,
    )


@pytest.fixture
def mock_vad_session() -> MagicMock:
    """Mock onnxruntime session that returns controllable probabilities."""
    session = MagicMock()
    session.get_inputs.return_value = [
        MagicMock(name="audio"),
        MagicMock(name="sample_rate"),
    ]
    session.get_outputs.return_value = [MagicMock(name="output")]
    return session


def test_missing_model_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        VAD(model_path="/nonexistent/silero_vad.onnx")


def test_is_speech_returns_true_above_threshold(
    mock_vad_session, speech_segment
) -> None:
    with patch("onnxruntime.InferenceSession", return_value=mock_vad_session):
        vad = VAD(model_path="/fake/silero_vad.onnx", threshold=0.5)
        # Mock: model returns 0.8 (speech)
        mock_vad_session.run.return_value = [np.array([[0.8]])]
        is_speech, prob = vad.is_speech(speech_segment)
        assert is_speech is True
        assert prob == 0.8


def test_is_speech_returns_false_below_threshold(
    mock_vad_session, speech_segment
) -> None:
    with patch("onnxruntime.InferenceSession", return_value=mock_vad_session):
        vad = VAD(model_path="/fake/silero_vad.onnx", threshold=0.5)
        # Mock: model returns 0.2 (silence)
        mock_vad_session.run.return_value = [np.array([[0.2]])]
        is_speech, prob = vad.is_speech(speech_segment)
        assert is_speech is False
        assert prob == 0.2


def test_is_speech_input_shape_is_correct(
    mock_vad_session, speech_segment
) -> None:
    """Verify the audio array sent to the model has shape [1, N]."""
    with patch("onnxruntime.InferenceSession", return_value=mock_vad_session):
        vad = VAD(model_path="/fake/silero_vad.onnx", threshold=0.5)
        mock_vad_session.run.return_value = [np.array([[0.8]])]
        vad.is_speech(speech_segment)

        # Check what was passed to session.run
        call_args = mock_vad_session.run.call_args
        input_feed = call_args[0][1]  # second positional arg to run()
        audio_input = input_feed["audio"]
        assert audio_input.shape == (1, 480)  # batch=1, 480 samples
        assert audio_input.dtype == np.float32


def test_is_speech_includes_sample_rate(
    mock_vad_session, speech_segment
) -> None:
    """Verify sample rate is passed to the model."""
    with patch("onnxruntime.InferenceSession", return_value=mock_vad_session):
        vad = VAD(model_path="/fake/silero_vad.onnx", threshold=0.5)
        mock_vad_session.run.return_value = [np.array([[0.8]])]
        vad.is_speech(speech_segment)

        call_args = mock_vad_session.run.call_args
        input_feed = call_args[0][1]
        assert "sample_rate" in input_feed
        assert input_feed["sample_rate"] == 16000  # or whatever format silero expects


def test_process_returns_none_when_model_not_loaded(speech_segment) -> None:
    """process() should return None if model failed to load."""
    vad = VAD.__new__(VAD)
    vad._session = None
    result = vad.process(speech_segment)
    assert result is None