FROM python:3.11-slim

# =============================================================================
# incabin-voice-assistant — CPU-only Docker image
# =============================================================================
# Why slim? Small attack surface, fast builds. We explicitly avoid CUDA/base
# images with GPU drivers because this pipeline targets CPU (embedded automotive
# head units rarely have discrete GPUs).
#
# Build:  docker build -t incabin-assistant .
# Run:    docker run --rm -it --device /dev/snd incabin-assistant
#   (--device /dev/snd gives the container access to the host sound card on Linux)
# =============================================================================

# System dependencies for PortAudio (PyAudio backend) and model runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libasound2-dev \
    libportaudio2 \
    libportaudiocpp0 \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src ./src
COPY pyproject.toml .

# Install the package in editable mode for development
RUN pip install --no-cache-dir -e .

# Default models directory (models are gitignored; mount at runtime or copy in)
ENV INCABIN_MODELS_DIR=/app/models
ENV INCABIN_SAMPLE_RATE=16000
ENV INCABIN_CHANNELS=1

# Entry point: run the assistant pipeline
CMD ["python", "-m", "incabin_assistant.pipeline"]
