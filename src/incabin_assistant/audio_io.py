"""
incabin_assistant.audio_io — Real audio input/output with ring buffer.

WHY THIS MODULE EXISTS
----------------------
Every voice pipeline starts and ends with audio:
    Microphone  →  ring buffer  →  [wake word / VAD / ASR]  →  speaker

We need:
  1. Non-blocking microphone capture (the mic callback must never wait for ASR).
  2. A thread-safe ring buffer so the capture thread and processing thread
     can run at different speeds without dropping audio or corrupting memory.
  3. Clean resource cleanup (close the stream when the program exits).
  4. Real audio only — no synthetic simulation. For testing without a live
     microphone, use WAVFileReader with real recorded .wav files. The pipeline
     receives identical AudioSegment objects either way.

TWO AUDIO SOURCES (both produce AudioSegment):
  - AudioIO:          Live microphone via PyAudio (requires libportaudio2)
  - WAVFileReader:    Real .wav file via Python stdlib `wave` (no deps)

PYTHON CONCEPTS TAUGHT HERE:
    - Context manager protocol (__enter__ / __exit__) — "with" statement safety
    - threading.Lock — protecting shared state between threads
    - collections.deque(maxlen=...) — fixed-size ring buffer (O(1) append/pop)
    - Dataclasses — simple immutable records for audio chunks
    - Type hints (List, Optional, Tuple) — self-documenting, IDE-friendly
    - Callback-based streaming (PyAudio) vs blocking file read
    - Lazy imports (PyAudio imported only when AudioIO.start() is called)
    - if __name__ == "__main__" — safe module execution
    - The `wave` module (stdlib) for reading real audio files
"""

from __future__ import annotations

import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional

import numpy as np

from .config import AudioConfig, settings

# ---------------------------------------------------------------------------
# AudioSegment — a typed record of one chunk of audio
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AudioSegment:
    """
    Immutable container for a chunk of PCM audio.

    frozen=True means once created, you cannot change its samples or
    timestamp. This prevents bugs where one pipeline stage accidentally
    modifies audio that another stage is still reading.

    Attributes:
        samples: float32 numpy array in range [-1.0, 1.0], shape (n_samples,), mono
        timestamp_ms: when this chunk was captured (monotonic clock)
        sample_rate: samples per second (should always be 16000)
    """
    samples: np.ndarray
    timestamp_ms: float
    sample_rate: int = settings.sample_rate


# ---------------------------------------------------------------------------
# RingBuffer — thread-safe fixed-size buffer of AudioSegment
# ---------------------------------------------------------------------------
class RingBuffer:
    """
    A producer-consumer buffer for audio.

    Producer: microphone callback thread or WAVFileReader (appends new audio).
    Consumer: pipeline processing thread (pops audio to analyze).

    We use collections.deque with maxlen because:
      - Append and pop are O(1) — critical for real-time audio.
      - When maxlen is reached, old items are auto-discarded (FIFO).
        In audio, dropping the oldest audio is acceptable; we care about
        the most recent sound (e.g. a wake word just spoken).
      - It is implemented in C — faster than a Python list for this use.

    Thread safety: a threading.Lock ensures the producer and consumer
    never modify the deque simultaneously, which would corrupt it.
    """

    def __init__(self, maxlen: int = AudioConfig.frame_samples * 66) -> None:
        """
        Args:
            maxlen: maximum number of AudioSegment items.
                    Default holds ~2 seconds of 30 ms frames.
        """
        self._buffer: deque[AudioSegment] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        # _not_empty lets the consumer sleep efficiently instead of busy-waiting
        self._not_empty = threading.Condition(self._lock)

    def put(self, segment: AudioSegment) -> None:
        """Producer calls this to append a new segment (thread-safe)."""
        with self._lock:
            self._buffer.append(segment)
            # Wake up any thread waiting in get()
            self._not_empty.notify()

    def get(self, timeout: Optional[float] = None) -> Optional[AudioSegment]:
        """
        Consumer calls this to pop the oldest segment.

        Args:
            timeout: seconds to wait if empty. None = wait forever.

        Returns:
            AudioSegment or None if timeout elapsed with no audio.
        """
        with self._not_empty:
            if not self._buffer:
                # Wait until producer notifies us, or timeout expires
                got = self._not_empty.wait(timeout=timeout)
                if not got and not self._buffer:
                    return None
            return self._buffer.popleft()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)


# ---------------------------------------------------------------------------
# WAVFileReader — read real .wav files as AudioSegment stream
# ---------------------------------------------------------------------------
class WAVFileReader:
    """
    Reads a real .wav file and yields AudioSegment objects frame by frame.

    This uses Python's stdlib `wave` module — no external dependencies,
    no compilation needed. It's perfect for testing the pipeline with
    real recorded speech when you don't have a live microphone.

    The file must be mono, 16-bit PCM, 16000 Hz (matching our config).
    If your .wav is stereo or a different sample rate, resample/convert
    it first (e.g. with ffmpeg or pydub).

    Args:
        wav_path: Path to the .wav file.
        frame_duration_ms: Duration of each yielded frame in milliseconds.
    """

    def __init__(self, wav_path: str | Path, frame_duration_ms: int = 30) -> None:
        self.wav_path = Path(wav_path)
        self.frame_duration_ms = frame_duration_ms
        self._wf: Optional[wave.Wave_read] = None

    def __enter__(self) -> "WAVFileReader":
        self._open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _open(self) -> None:
        """Open the .wav file and validate its format."""
        self._wf = wave.open(str(self.wav_path), "rb")

        n_channels = self._wf.getnchannels()
        sample_width = self._wf.getsampwidth()
        frame_rate = self._wf.getframerate()

        if n_channels != 1:
            raise ValueError(
                f"{self.wav_path} has {n_channels} channels. "
                f"We require mono (1 channel). Convert with ffmpeg first."
            )
        if sample_width != 2:
            raise ValueError(
                f"{self.wav_path} has sample width {sample_width} bytes. "
                f"We require 16-bit PCM (2 bytes). Convert with ffmpeg first."
            )
        if frame_rate != settings.sample_rate:
            raise ValueError(
                f"{self.wav_path} has sample rate {frame_rate} Hz. "
                f"We require {settings.sample_rate} Hz. Resample with ffmpeg first."
            )

    def read_frames(self) -> Iterator[AudioSegment]:
        """
        Yield AudioSegment objects, one per frame_duration_ms chunk.

        Each segment contains `frame_samples` samples (480 for 30 ms at 16 kHz).
        The last segment may be shorter if the file doesn't divide evenly.
        """
        if self._wf is None:
            raise RuntimeError("WAV file not opened. Use 'with WAVFileReader(...) as reader:'")

        frame_samples = int(settings.sample_rate * self.frame_duration_ms / 1000)

        while True:
            raw_frames = self._wf.readframes(frame_samples)
            if not raw_frames:
                break  # end of file

            # Convert raw int16 bytes to float32 numpy array [-1.0, 1.0]
            samples_int16 = np.frombuffer(raw_frames, dtype=np.int16)
            samples_float32 = samples_int16.astype(np.float32) / 32768.0

            segment = AudioSegment(
                samples=samples_float32,
                timestamp_ms=time.time() * 1000.0,
                sample_rate=settings.sample_rate,
            )
            yield segment

    def close(self) -> None:
        """Close the wave file handle."""
        if self._wf is not None:
            self._wf.close()
            self._wf = None


# ---------------------------------------------------------------------------
# AudioIO — live microphone input + speaker output (PyAudio)
# ---------------------------------------------------------------------------
class AudioIO:
    """
    Manages PyAudio streams for live microphone capture and speaker playback.

    PyAudio is imported LAZY (inside start()) so this module can be imported
    and tested with WAVFileReader even when PyAudio/PortAudio isn't installed.
    You only need PyAudio when you want a live microphone.

    Design: two independent PyAudio streams:
      1. Input stream (microphone) — uses a callback that pushes audio into
         the RingBuffer. Non-blocking: returns immediately after enqueueing.
      2. Output stream (speaker) — writes TTS audio. Blocking write is fine
         here because TTS runs on its own thread and latency is less critical.

    Why PyAudio? It wraps PortAudio, a mature C library with backends for
    Windows (WASAPI/DirectSound), macOS (CoreAudio), and Linux (ALSA/Pulse).
    One codebase, all platforms.
    """

    def __init__(
        self,
        ring_buffer: Optional[RingBuffer] = None,
        input_callback: Optional[Callable[[AudioSegment], None]] = None,
    ) -> None:
        """
        Args:
            ring_buffer: shared buffer; if None we create one.
            input_callback: optional function called on every new segment
                            (e.g. for real-time VAD). Receives AudioSegment.
        """
        self.config = AudioConfig()
        self.ring_buffer = ring_buffer or RingBuffer()
        self.input_callback = input_callback

        self._pa = None
        self._input_stream = None
        self._output_stream = None
        self._running = False
        self._lock = threading.Lock()

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "AudioIO":
        """Allows: with AudioIO() as audio: ...  (auto-cleanup on exit)"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Guarantees stop() is called even if an exception occurs."""
        self.stop()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Open the PyAudio instance and start the input stream.

        Raises:
            ImportError: If PyAudio is not installed. Install with:
                         pip install PyAudio  (also needs libportaudio2)
        """
        # Lazy import: only import PyAudio when we actually need live audio
        import pyaudio

        with self._lock:
            if self._running:
                return
            self._running = True

            self._pa = pyaudio.PyAudio()
            self._start_hardware(pyaudio)

    def stop(self) -> None:
        """Close streams and terminate PyAudio. Safe to call multiple times."""
        with self._lock:
            if not self._running:
                return
            self._running = False

            for stream in (self._input_stream, self._output_stream):
                if stream is not None:
                    try:
                        stream.stop_stream()
                        stream.close()
                    except Exception:
                        # best-effort cleanup; never raise in stop()
                        pass
                self._input_stream = None
                self._output_stream = None

            if self._pa is not None:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

    # -- hardware input ----------------------------------------------------
    def _start_hardware(self, pyaudio_module) -> None:
        """Open a real microphone stream using PyAudio callback mode."""

        def _callback(
            in_data: bytes,
            frame_count: int,
            time_info: dict,
            status: int,
        ) -> tuple[bytes, int]:
            """
            PyAudio calls this on the audio device's thread whenever a
            buffer of microphone audio is ready.

            CRITICAL: This runs in a high-priority audio thread. Do NOT do
            heavy work here (no ASR, no file I/O). Just convert bytes to
            numpy, wrap in AudioSegment, and push to the ring buffer.
            Return (data, pyaudio.paContinue) to keep streaming.
            """
            # Convert raw bytes (little-endian int16) to numpy array
            samples = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
            segment = AudioSegment(
                samples=samples,
                timestamp_ms=time.time() * 1000.0,
                sample_rate=self.config.sample_rate,
            )
            self.ring_buffer.put(segment)

            if self.input_callback is not None:
                # Non-blocking: fire callback, don't wait for result
                try:
                    self.input_callback(segment)
                except Exception:
                    # Never let a callback exception kill the audio thread
                    pass

            return (in_data, pyaudio_module.paContinue)

        self._input_stream = self._pa.open(
            format=pyaudio_module.paInt16,
            channels=self.config.channels,
            rate=self.config.sample_rate,
            input=True,
            frames_per_buffer=self.config.frame_samples,
            stream_callback=_callback,
        )
        self._input_stream.start_stream()

    # -- hardware output ---------------------------------------------------
    def play(self, samples: np.ndarray, sample_rate: int | None = None) -> None:
        """
        Play audio samples on the speaker (blocking).

        Args:
            samples: float32 numpy array in range [-1.0, 1.0], mono
            sample_rate: must match config (default settings.sample_rate)
        """
        # Lazy import: PyAudio needed for playback
        import pyaudio

        if sample_rate is None:
            sample_rate = self.config.sample_rate

        # Convert float32 [-1,1] to int16 bytes for PortAudio
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

        with self._lock:
            if self._output_stream is None:
                self._output_stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=self.config.channels,
                    rate=sample_rate,
                    output=True,
                    frames_per_buffer=self.config.frame_samples,
                )
        self._output_stream.write(pcm)

    # -- read from ring buffer ---------------------------------------------
    def read(self, timeout: Optional[float] = 1.0) -> Optional[AudioSegment]:
        """Pop one segment from the ring buffer (consumer side)."""
        return self.ring_buffer.get(timeout=timeout)

    # -- info --------------------------------------------------------------
    def is_running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# Standalone test: read a real .wav file, play it back (loopback)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    """
    Run this file directly to test audio I/O with a real .wav file:

        python -m incabin_assistant.audio_io path/to/test.wav

    What it does:
        1. Opens a real .wav file via WAVFileReader.
        2. Reads all frames into a list (simulating mic capture).
        3. Plays them back via PyAudio speaker output (loopback).
        4. Prints stats: total samples, duration, peak amplitude.

    This verifies the full audio path before we add wake word / ASR.
    Requires a real .wav file (mono, 16-bit PCM, 16000 Hz).
    """
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m incabin_assistant.audio_io <path_to_wav_file>")
        print("")
        print("Example: python -m incabin_assistant.audio_io data/test_utterances/hello.wav")
        print("")
        print("To create a test .wav file:")
        print("  ffmpeg -f lavfi -i sine=frequency=440:duration=3 -ar 16000 -ac 1 test.wav")
        sys.exit(1)

    wav_path = sys.argv[1]
    print(f"[audio_io] Reading real audio file: {wav_path}")
    print(f"[audio_io] Sample rate: {settings.sample_rate} Hz")
    print(f"[audio_io] Channels: {settings.channels}")
    print(f"[audio_io] Frame size: {AudioConfig.frame_samples} samples "
          f"({AudioConfig.frame_duration_ms} ms)")

    collected: List[AudioSegment] = []

    try:
        with WAVFileReader(wav_path) as reader:
            for seg in reader.read_frames():
                collected.append(seg)
                rms = float(np.sqrt(np.mean(seg.samples ** 2)))
                if len(collected) % 10 == 0:
                    print(f"  ... read {len(collected)} frames, RMS={rms:.4f}")
    except FileNotFoundError:
        print(f"[audio_io] ERROR: File not found: {wav_path}")
        sys.exit(1)
    except ValueError as exc:
        print(f"[audio_io] ERROR: {exc}")
        sys.exit(1)

    print(f"[audio_io] Read {len(collected)} frames from {wav_path}")

    if not collected:
        print("[audio_io] No audio frames read. Check the .wav file.")
        sys.exit(1)

    # Concatenate all segments into one float32 array
    all_samples = np.concatenate([seg.samples for seg in collected])
    duration_s = len(all_samples) / settings.sample_rate
    peak = float(np.max(np.abs(all_samples)))
    rms = float(np.sqrt(np.mean(all_samples ** 2)))

    print(f"[audio_io] Total samples: {len(all_samples)}")
    print(f"[audio_io] Duration: {duration_s:.2f} s")
    print(f"[audio_io] Peak amplitude: {peak:.4f}")
    print(f"[audio_io] RMS: {rms:.4f}")

    # Playback loopback (requires PyAudio)
    print("[audio_io] Playing back recorded audio...")
    try:
        audio_play = AudioIO()
        audio_play.start()
        audio_play.play(all_samples.astype(np.float32))
        audio_play.stop()
        print("[audio_io] Playback complete.")
    except ImportError as exc:
        print(f"[audio_io] Skipping playback: {exc}")
    print("[audio_io] Done.")
