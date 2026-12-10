FROM python:3.12-slim

# Create non-root system user and group
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

WORKDIR /app

# Install build/runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies (including shared agentprobe SDK for diff/comparison logic)
COPY packages/sdk /tmp/sdk
COPY services/api/pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /tmp/sdk && \
    pip install --no-cache-dir . && \
    rm -rf /tmp/sdk

# Copy application source code and migrations
COPY services/api/app ./app
COPY services/api/alembic ./alembic
COPY services/api/alembic.ini .

# Change ownership to non-root user
RUN chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=3s --retries=5 --start-period=5s \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

