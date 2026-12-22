# Hugging Face Spaces (Docker SDK) entrypoint for AI Customer Support Agent backend.
# Default port on Hugging Face Spaces is 7860.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    HF_HOME=/tmp/hf_cache \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app
COPY data ./data

RUN mkdir -p /app/storage /app/data/chroma && chmod -R 777 /app

EXPOSE 7860

CMD ["sh", "-c", "python -m app.seed || true; python -m app.rag.ingest && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
