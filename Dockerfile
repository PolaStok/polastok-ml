# ===========================================================
# Dockerfile — PolaStok Forecasting API
# Dioptimasi untuk GCP Cloud Run dengan budget terbatas:
# - Multi-stage build untuk memperkecil image size
# - Non-root user untuk keamanan
# - Health check endpoint /health
# ===========================================================

# Stage 1: Builder — install dependencies
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy dan install requirements dulu (memanfaatkan Docker layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# Stage 2: Runtime — image final yang lebih kecil
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages dari builder
COPY --from=builder /root/.local /root/.local

# Copy source code
COPY src/     ./src/
COPY api/     ./api/
COPY models/  ./models/

# Buat direktori yang diperlukan
RUN mkdir -p models

# Non-root user untuk keamanan
RUN useradd --create-home appuser
RUN chown -R appuser:appuser /app
USER appuser

# PATH untuk packages yang diinstall dengan --user
ENV PATH=/root/.local/bin:$PATH

# Port yang digunakan Cloud Run (wajib 8080)
ENV PORT=8080
EXPOSE 8080

# Health check — Cloud Run menggunakan ini untuk verifikasi container sehat
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

# Jalankan FastAPI dengan uvicorn
CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8080", \
     "--workers", "1"]
