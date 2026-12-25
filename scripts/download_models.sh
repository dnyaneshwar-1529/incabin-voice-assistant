# #!/usr/bin/env bash
# # =============================================================================
# # scripts/download_models.sh — Download quantized models for the voice assistant
# # =============================================================================
# # Run this once before running the pipeline:
# #   chmod +x scripts/download_models.sh
# #   ./scripts/download_models.sh
# #
# # Models are large binary files. We don't commit them to git; this script
# # fetches the exact quantized versions we need.
# #
# # MODEL SOURCES:
# #   - Wake word: openWakeWord pre-trained models (GitHub releases)
# #   - VAD: silero-vad ONNX (official repository)
# #   - ASR: whisper.cpp GGML quantized models (github.com/ggerganov/whisper.cpp)
# #   - TTS: Piper ONNX models (github.com/rhasspy/piper)
# # =============================================================================

# set -euo pipefail

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# MODELS_DIR="$PROJECT_DIR/models"

# echo "[download_models] Project directory: $PROJECT_DIR"
# echo "[download_models] Models directory:  $MODELS_DIR"

# # -----------------------------------------------------------------------------
# # Helper: download a file if it doesn't already exist
# # -----------------------------------------------------------------------------
# download_if_missing() {
#     local url="$1"
#     local dest="$2"
#     local label="$3"

#     mkdir -p "$(dirname "$dest")"

#     if [[ -f "$dest" ]]; then
#         echo "[download_models] $label already exists — skipping: $dest"
#         return 0
#     fi

#     echo "[download_models] Downloading $label → $dest"
#     if command -v curl &>/dev/null; then
#         curl -L --fail --retry 3 --retry-delay 5 -o "$dest" "$url"
#     elif command -v wget &>/dev/null; then
#         wget -q --tries=3 -O "$dest" "$url"
#     else
#         echo "[download_models] ERROR: Neither curl nor wget is available." >&2
#         return 1
#     fi

#     echo "[download_models] Downloaded $label"
# }

# # -----------------------------------------------------------------------------
# # 1. Wake word model (openWakeWord)
# # -----------------------------------------------------------------------------
# # openWakeWord provides pre-trained models on GitHub. We use "hey_mycroft" as
# # a placeholder — replace with your custom "hey_incabin" model when trained.
# # Source: https://github.com/openwakeword/openWakeWord
# WAKeword_DIR="$MODELS_DIR/wake_word"
# mkdir -p "$WAKeword_DIR"

# # Download a pre-trained wake word model if available
# download_if_missing \
#     "https://github.com/openwakeword/openWakeWord/raw/main/openwakeword/model/hey_mycroft.onnx" \
#     "$WAKeword_DIR/hey_incabin.onnx" \
#     "wake word model (hey_mycroft → hey_incabin)"

# echo ""
# echo "[download_models] NOTE: Replace $WAKeword_DIR/hey_incabin.onnx with your"
# echo "              custom-trained 'Hey Incabin' model when you have one."
# echo ""

# # -----------------------------------------------------------------------------
# # 2. VAD model (silero-vad ONNX)
# # -----------------------------------------------------------------------------
# VAD_DIR="$MODELS_DIR/vad"
# mkdir -p "$VAD_DIR"

# download_if_missing \
#     "https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx" \
#     "$VAD_DIR/silero_vad.onnx" \
#     "silero-vad ONNX model"

# # -----------------------------------------------------------------------------
# # 3. ASR model (whisper.cpp quantized GGML)
# # -----------------------------------------------------------------------------
# ASR_DIR="$MODELS_DIR/asr"
# mkdir -p "$ASR_DIR"

# # whisper.cpp tiny.en q8_0 (good accuracy/speed trade-off for CPU)
# download_if_missing \
#     "https://github.com/ggerganov/whisper.cpp/releases/download/v1.0.0/ggml-tiny.en-q8_0.bin" \
#     "$ASR_DIR/ggml-tiny.en-q8_0.bin" \
#     "whisper.cpp tiny.en q8_0 model"

# # -----------------------------------------------------------------------------
# # 4. TTS model (Piper ONNX)
# # -----------------------------------------------------------------------------
# TTS_DIR="$MODELS_DIR/tts"
# mkdir -p "$TTS_DIR"

# # Piper lessac medium voice (American English, good quality, small)
# download_if_missing \
#     "https://github.com/rhasspy/piper/releases/download/v1.0.0/en_US-lessac-medium.onnx" \
#     "$TTS_DIR/en_US-lessac-medium.onnx" \
#     "Piper en_US-lessac-medium TTS model"

# echo ""
# echo "[download_models] All models downloaded to $MODELS_DIR"
# echo "[download_models] You can now run: python -m incabin_assistant.audio_io --sim"




#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="$PROJECT_DIR/models"

echo "Downloading voice assistant models..."

download_model() {
    local url="$1"
    local dest="$2"

    mkdir -p "$(dirname "$dest")"

    if [[ -s "$dest" ]]; then
        echo "Already exists: $dest"
        return
    fi

    echo "Downloading: $dest"

    local tmp="${dest}.part"
    rm -f "$tmp"

    if curl -fL \
        --retry 3 \
        --retry-delay 5 \
        -o "$tmp" "$url"; then

        if [[ ! -s "$tmp" ]]; then
            echo "ERROR: Empty download: $url"
            rm -f "$tmp"
            return 1
        fi

        mv "$tmp" "$dest"
        echo "SUCCESS: $dest"
    else
        rm -f "$tmp"
        echo "ERROR: Download failed: $url"
        return 1
    fi
}

# ============================================
# 1. Wake Word
# ============================================

download_model \
"https://raw.githubusercontent.com/dscripka/openWakeWord/main/openwakeword/resources/models/hey_mycroft_v0.1.onnx" \
"$MODELS_DIR/wake_word/hey_mycroft_v0.1.onnx"

# ============================================
# 2. Silero VAD
# ============================================

download_model \
"https://raw.githubusercontent.com/snakers4/silero-vad/master/files/silero_vad.onnx" \
"$MODELS_DIR/vad/silero_vad.onnx"

# ============================================
# 3. Whisper ASR
# ============================================

download_model \
"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin" \
"$MODELS_DIR/asr/ggml-tiny.en-q8_0.bin"

# ============================================
# 4. Piper TTS
# ============================================

PIPER_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"

download_model \
"$PIPER_BASE/en_US-lessac-medium.onnx" \
"$MODELS_DIR/tts/en_US-lessac-medium.onnx"

# Piper also requires its JSON configuration

download_model \
"$PIPER_BASE/en_US-lessac-medium.onnx.json" \
"$MODELS_DIR/tts/en_US-lessac-medium.onnx.json"

echo ""
echo "========================================"
echo "All models downloaded successfully!"
echo "========================================"