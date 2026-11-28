# ──────────────────────────────────────────────────────────────────────────────
# ForgeAI – Multi-stage Dockerfile
#
# Stage 1: builder  – install Python deps into /install
# Stage 2: runtime  – lean final image with just what's needed
#
# Env vars expected at runtime (pass via docker-compose or -e):
#   FORGEAI_API_TOKEN   – bearer token for the API
#   OLLAMA_BASE_URL     – e.g. http://host.docker.internal:11500
#   GROQ_API_KEY        – optional (for Groq provider)
#   GEMINI_API_KEY      – optional (for Gemini provider)
#   APP_MODE            – "user" (default) or "dev" (for the dev dashboard)
# ──────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# System deps for PyMuPDF (PDF parsing) and faiss-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
# Install all Python dependencies (including UI packages) into /install
RUN pip install --upgrade pip && \
    pip install --prefix=/install --no-cache-dir ".[ui]"

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Runtime-only system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY forgeai/   forgeai/
COPY api/       api/
COPY ui/        ui/
COPY cli/       cli/
COPY prompts/   prompts/
COPY config.yaml .
COPY .streamlit/ .streamlit/

# Create writable data directories (HF Spaces runs as UID 1000)
RUN mkdir -p runs && chmod -R 777 /app

# Healthcheck for the API
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f -H "Authorization: Bearer ${FORGEAI_API_TOKEN}" \
        http://localhost:8000/health || exit 1

# Expose ports (8000 API, 8501 User UI, 8502 Dev UI, 7860 HF Spaces)
EXPOSE 8000 8501 8502 7860

# Default env (overridable via docker-compose or HF Spaces Secrets)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FORGEAI_API_URL=http://localhost:8000 \
    FORGEAI_API_TOKEN=forgeai-dev-token \
    APP_MODE=user \
    PORT=7860

# Entrypoint: start both API and selected UI via a small shell script
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh && \
    chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["docker-entrypoint.sh"]
