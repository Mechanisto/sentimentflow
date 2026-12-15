# Stage 1: Builder (unduh wheel PyTorch CPU-only & dependensi tanpa bloat build tools)
FROM python:3.11-slim AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.4.1+cpu -r requirements.txt

# Stage 2: Runtime (python-slim, non-root user, tanpa secret)
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    MODEL_DIR=/models

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Buat non-root user
RUN useradd -m -u 10001 appuser && mkdir -p /models /tmp/huggingface \
    && chown -R appuser:appuser /app /models /tmp/huggingface

COPY --chown=appuser:appuser app.py download_model.py ./

USER appuser

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
