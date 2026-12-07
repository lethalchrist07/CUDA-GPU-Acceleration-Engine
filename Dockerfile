# NEXORA Production Dockerfile (Multi-Stage Single-Server Web Service for Render)
# Stage 1 builds the React frontend from clean-clone source; Stage 2 runs FastAPI in Public Demo Mode.

FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

# Prevent Python from writing .pyc files, enable unbuffered logging, and enforce Public Demo Mode defaults.
# Single-worker constraint: in-memory OwnerSessionManager and AuthRateLimiter require --workers 1 / WEB_CONCURRENCY=1.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CUDA_ENGINE_HOST=0.0.0.0 \
    CUDA_ENGINE_PORT=8000 \
    CUDA_ENGINE_DEVICE=cpu \
    NEXORA_FORCE_FALLBACK=1 \
    CUDA_ENGINE_ENV=production \
    CUDA_ENGINE_DEMO_MODE=1 \
    CUDA_ENGINE_SESSION_COOKIE_SECURE=1 \
    CUDA_ENGINE_TRUST_CF_HEADERS=0 \
    WEB_CONCURRENCY=1 \
    CUDA_ENGINE_DB_PATH=/app/data/training_jobs.db

WORKDIR /app

# Install minimal system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU first to avoid downloading multi-gigabyte CUDA binaries on Render
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "torch>=2.4.0,<2.7.0" --index-url https://download.pytorch.org/whl/cpu

# Install remaining production dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source directories and compiled frontend assets
COPY backend/ /app/backend/
COPY engine/ /app/engine/
COPY custom_kernels/ /app/custom_kernels/
COPY data/ /app/data/
COPY results/ /app/results/
COPY checkpoints/ /app/checkpoints/
COPY --from=frontend-builder /frontend/dist/ /app/frontend/dist/
COPY LICENSE NOTICE THIRD_PARTY_LICENSES.md /app/

# Create unprivileged runtime user and restrict /app/data permissions
RUN useradd --create-home --shell /usr/sbin/nologin nexora && \
    mkdir -p /app/data && \
    chown -R nexora:nexora /app/data /app/results /app/checkpoints && \
    chmod 750 /app/data

USER nexora

# Expose default port
EXPOSE 8000

# Start single-worker Uvicorn, dynamically binding to Render's PORT environment variable
CMD ["sh", "-c", "exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
