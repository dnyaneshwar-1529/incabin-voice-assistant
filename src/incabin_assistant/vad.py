"""
incabin_assistant.vad — Voice Activity Detection using silero-vad (ONNX).

WHY THIS MODULE EXISTS
----------------------
VAD is the gate between wake word and ASR. It answers: "Is this audio speech?"
If yes → pass to ASR. If no → drop it (saves CPU on silence/noise).

silero-vad via ONNX Runtime:
  - Input:  float32 numpy array of audio samples, shape [1, N]
  - Input:  sample rate (int)
  - Output: speech probability float [0.0, 1.0]

PYTHON CONCEPTS YOU'LL PRACTICE:
    - Lazy imports (onnxruntime imported only when model is loaded)
    - ONNX InferenceSession: create_session(), run(input_feed)
    - Input/output tensor names (onnxruntime uses named inputs)
    - numpy array reshaping for model input
    - Threshold comparison with hysteresis (optional but good)
    - Logging instead of print()
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .audio_io import AudioSegment
from .config import settings

logger = logging.getLogger(__name__)


class VAD:
    """
    Voice Activity Detection wrapper around silero-vad ONNX model.

    Args:
        model_path: Path to silero_vad.onnx
        threshold: Speech probability threshold [0.0, 1.0]. Above = speech.
        sample_rate: Expected audio sample rate (16000 for silero-vad)

    Raises:
        FileNotFoundError: If model file doesn't exist.
        RuntimeError: If onnxruntime is not installed.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        threshold: float = 0.5,
        sample_rate: int = settings.sample_rate,
    ) -> None:
        self.model_path = Path(model_path) if model_path else settings.models_dir / "vad" / settings.vad_model
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._session = None  # TODO: load ONNX model here
        self._input_names = []  # TODO: populate from session.get_inputs()
        self._output_names = []  # TODO: populate from session.get_outputs()

        self._load_model()

    # ------------------------------------------------------------------
    # TODO #1: Implement _load_model()
    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """
        Load the silero-vad ONNX model using onnxruntime.InferenceSession.

        Steps:
        1. Check if self.model_path.exists(). If not, raise FileNotFoundError.
        2. Import onnxruntime lazily (inside this method).
        3. Create session: onnxruntime.InferenceSession(str(self.model_path))
        4. Store input names: [inp.name for inp in session.get_inputs()]
        5. Store output names: [out.name for out in session.get_outputs()]
        6. Log that model loaded successfully.
        """
        raise NotImplementedError("TODO: implement _load_model()")

    # ------------------------------------------------------------------
    # TODO #2: Implement is_speech()
    # ------------------------------------------------------------------
    def is_speech(self, segment: AudioSegment) -> tuple[bool, float]:
        """
        Run VAD inference on one AudioSegment.

        Args:
            segment: AudioSegment from ring buffer (float32, mono, 16kHz).

        Returns:
            (is_speech: bool, probability: float)
            - is_speech: True if probability >= self.threshold
            - probability: raw speech probability from model [0.0, 1.0]

        Steps:
        1. Check self._session is not None. If None, raise RuntimeError.
        2. Convert segment.samples to the shape the model expects:
           silero-vad wants shape [1, N] (batch=1, samples=N), dtype float32.
           Use: samples = segment.samples.reshape(1, -1).astype(np.float32)
        3. Build input_feed dict: {input_name: samples_array, ...}
           silero-vad typically needs two inputs: "audio" and "sample_rate"
           Check self._input_names to know exact names.
        4. Run inference: outputs = self._session.run(self._output_names, input_feed)
        5. Extract probability: outputs[0] is typically a 1-element array.
           probability = float(outputs[0][0]) or similar.
        6. Return (probability >= self.threshold, probability)
        """
        raise NotImplementedError("TODO: implement is_speech()")

    # ------------------------------------------------------------------
    # TODO #3: Implement process() (convenience wrapper)
    # ------------------------------------------------------------------
    def process(self, segment: AudioSegment) -> Optional[tuple[bool, float]]:
        """
        Process one segment and return speech decision.

        Returns None if model not loaded, otherwise (is_speech, probability).
        """
        if self._session is None:
            return None
        return self.is_speech(segment)