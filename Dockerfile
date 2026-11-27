# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY kassist ./kassist
COPY scripts/build_corpus.py ./scripts/build_corpus.py
# Bake the corpus + warm embedding cache into the image so cold start does not rebuild the index.
# Replace this step with a GCS/Firestore load for a real corpus.
RUN python scripts/build_corpus.py --out data/corpus/docs.jsonl --eval-dir /tmp/eval \
 && KA_CORPUS=data/corpus/docs.jsonl KA_CACHE=data/cache python -c "from kassist.app import build_assistant; build_assistant()"
ENV KA_CORPUS=data/corpus/docs.jsonl KA_CACHE=data/cache PORT=8080
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8080
# Cloud Run sets PORT. One worker per instance; scale with instances (concurrency below).
CMD ["sh", "-c", "exec uvicorn kassist.server:app --host 0.0.0.0 --port ${PORT} --workers 1"]
