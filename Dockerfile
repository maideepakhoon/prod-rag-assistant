FROM python:3.12-slim

# Create a non-root user (required by Hugging Face Spaces security policy)
RUN useradd -m -u 1000 user
WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache

# Install dependencies first so Docker caches this layer across code edits
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code, seed data, and web UI
COPY src/ ./src/
COPY data/indian_tax_rules_fy25_26.md ./data/indian_tax_rules_fy25_26.md
COPY static/ ./static/

# Give the non-root user write access for Qdrant storage, uploads, and model cache
RUN mkdir -p /app/qdrant_storage /app/data/uploads /app/.cache && \
    chown -R user:user /app

USER user

EXPOSE 7860

# Uses port 7860 by default (Hugging Face Spaces) or $PORT if set by another host
CMD ["sh", "-c", "uvicorn rag_app.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]