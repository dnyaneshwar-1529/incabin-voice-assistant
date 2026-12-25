# Offline In-Cabin Voice Assistant

A fully offline voice pipeline for the car cabin: **wake word → VAD → ASR → intent → TTS**.
Built to learn production-grade edge AI development, step by step.

> 🎓 This is a **learning-first** project. Every file, design choice, and line of code
> is intended to teach *why* we do things, not just *how*.

## Hardware Target (design constraint)

We develop on a laptop but **design for embedded**:

| Resource | Dev Laptop | Embedded Target (mindset) |
|----------|-----------|---------------------------|
| CPU | Intel Core i3 | ARM Cortex-A / low-power x86 |
| RAM | 8 GB | 1–2 GB |
| Storage | SSD | small eMMC |
| GPU | None required | None — CPU only |
| Audio | Built-in mic/speakers | Automotive mic array + DSP |

**Implication:** All models are quantized (INT8/q8_0 or q4_0) and the pipeline targets CPU.

## Stack (MVP)

| Stage | Technology | Reason |
|-------|-----------|--------|
| Wake word | openWakeWord (ONNX) | Open source, offline, trainable |
| VAD | silero-vad (ONNX) | Tiny, accurate, CPU-friendly |
| ASR | whisper.cpp / faster-whisper (tiny, q8_0) | Strong small-model accuracy, INT8 support |
| Intent | Rule-based parser (pure Python) | Zero training data, deterministic, debuggable |
| TTS | Piper (ONNX) | Lightweight offline TTS |
| Orchestration | Python (MVP) → C++ hot path (later) | Python for learning; C++ only where profiling justifies it |
| Packaging | Docker (CPU-only) | Reproducible, ECU-like deployment |

## Directory Layout

```
incabin-voice-assistant/
├── README.md
├── requirements.txt          # pinned Python dependencies
├── Dockerfile                # CPU-only runtime image
├── pyproject.toml            # packaging
├── src/incabin_assistant/    # Python package
│   ├── __init__.py
│   ├── config.py             # pydantic settings (paths, thresholds)
│   ├── audio_io.py           # mic input, speaker output, ring buffer
│   ├── wake_word.py          # (Phase 2) openWakeWord wrapper
│   ├── vad.py                # (Phase 3) silero-vad wrapper
│   ├── asr.py                # (Phase 3) faster-whisper wrapper
│   ├── intent.py             # (Phase 4) rule-based parser
│   ├── tts.py                # (Phase 4) Piper wrapper
│   ├── pipeline.py           # (Phase 5) orchestrates all stages
│   └── cli.py                # (Phase 5) command-line entry point
├── models/                   # quantized model binaries (gitignored)
├── scripts/                  # benchmarks, noise mixing, model downloads
├── tests/                    # unit + integration tests
├── data/                     # car noise samples, test utterances
└── docs/                     # architecture, benchmarks, noise testing
```

## Phase 1 — Audio I/O (current)

Goal: get microphone → ring buffer → speaker working end-to-end before adding any AI.

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux/WSL
# .venv\Scripts\activate         # Windows (native)
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Test audio (loopback)

**Option A — Simulation mode (WSL without audio forwarding):**

```bash
python -m incabin_assistant.audio_io --sim
```

**Option B — Real hardware (native Windows or WSL with PulseAudio):**

```bash
python -m incabin_assistant.audio_io
```

What happens:
1. Opens the microphone (or generates synthetic audio in sim mode).
2. Records 3 seconds into a thread-safe ring buffer.
3. Prints stats (samples, duration, peak, RMS).
4. Plays the audio back (loopback) so you can hear it.

### 4. Run under Docker (CPU-only)

```bash
docker build -t incabin-assistant .
# Linux host with sound device:
docker run --rm -it --device /dev/snd incabin-assistant python -m incabin_assistant.audio_io --sim
```

> ⚠️ WSL2 does not expose Windows audio devices to containers natively.
> Use `--sim` for logic testing, or run Python natively on Windows for real mic tests.

## What we learned in Phase 1

| Concept | Why it matters |
|---------|----------------|
| **Ring buffer** | Decouples mic capture from processing; prevents dropped audio |
| **Callback mode** | Mic thread never blocks on heavy inference |
| **Context manager** | Guarantees PyAudio streams are closed on exit |
| **Thread lock** | Protects shared buffer between producer/consumer |
| **float32 [-1,1] ↔ int16** | Standard PCM conversion for PortAudio |
| **16 kHz mono int16** | Sample rate all our speech models expect |

## Next Phase (Phase 2)

Add wake word detection with openWakeWord. The pipeline will:
1. Continuously stream mic audio into the ring buffer.
2. Run openWakeWord on each frame.
3. When "Hey Incabin" is detected, unlock the VAD/ASR pipeline.

## Benchmarks (placeholder — filled in Phase 6)

| Stage | FP32 Latency | INT8 Latency | RAM | CPU |
|-------|-------------|--------------|-----|-----|
| Wake word | TBD | TBD | TBD | TBD |
| VAD | TBD | TBD | TBD | TBD |
| ASR (tiny) | TBD | TBD | TBD | TBD |
| Intent | TBD | TBD | TBD | TBD |
| TTS | TBD | TBD | TBD | TBD |
| **E2E** | **TBD** | **TBD** | **TBD** | **TBD** |

## License

Personal learning project.
