FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir \
        torch==2.14.1 \
        --index-url https://download.pytorch.org/whl/cpu

# Install production dependencies
COPY backend/requirements-runtime.txt /app/requirements-runtime.txt

RUN python -m pip install --no-cache-dir \
    -r /app/requirements-runtime.txt && \
    python -c "import torch; assert torch.version.cuda is None; print('CPU-only PyTorch:', torch.__version__)"

# Create non-root application user
RUN useradd --create-home --uid 1000 appuser && \
    mkdir -p /app/chroma_db \
             /app/data \
             /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser

# Copy backend source
COPY --chown=appuser:appuser backend /app/backend

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=120s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
