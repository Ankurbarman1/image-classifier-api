# image-classifier-api — inference server image.
#
# Builds a CPU-servable image. For GPU inference, swap the base image for an
# NVIDIA torch image and adjust torch install to match your CUDA version.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Pillow / torchvision need a handful of system libraries on slim images.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install the package with its serving extras (pulls torch + fastapi + uvicorn).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

# The trained checkpoint + labels.json are expected to be provided at runtime,
# e.g. via a volume mount:  -v "$PWD/models:/app/models:ro"
COPY models ./models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health'); sys.exit(0)" || exit 1

CMD ["uvicorn", "classifier.serve:app", "--host", "0.0.0.0", "--port", "8000"]
