# Multi-stage build:
#   Stage 1 (builder) — install deps into an isolated prefix
#   Stage 2 (runtime) — copy only what's needed, keep the image lean

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime AS builder

WORKDIR /build

# System packages needed to compile some pip wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        gcc \
        g++ \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps into a prefix we can copy cleanly
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime AS runtime

LABEL maintainer="aattia@whitehelmet.sa"
LABEL description="Football analysis system — detection, tracking, pose, 3D mesh, events"

# Runtime system libraries (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy source — model weights are bind-mounted at runtime, not baked in
COPY src/      ./src/
COPY tests/    ./tests/
COPY data/annotations/ ./data/annotations/

# Non-root user for safety
RUN useradd --create-home appuser
USER appuser

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Default: run the test suite to verify the image is healthy
CMD ["python", "-m", "pytest", "tests/", "-v", "--tb=short"]
