# Step 9.2: container image for the Metamaterial Design Assistant API
#
# Build and run (from the project root):
#     docker compose up --build
# then open http://localhost:8000/docs
#
# The vector database (chroma_db/) and the API key (.env) are NOT copied into
# the image: the database is mounted at run time and the key is passed as an
# environment variable (see docker-compose.yml).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    MPLBACKEND=Agg

WORKDIR /app

# 1. Dependencies first: this layer is cached and only rebuilt when the
#    requirements change. The extra index provides CPU-only PyTorch, which is
#    about 2 GB smaller than the default GPU build.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-docker.txt

# 2. Download the embedding model at build time, so containers start quickly
#    and need no download at run time. Must match EMBEDDING_MODEL in config.py.
ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# The model is now inside the image: never contact the Hugging Face hub at run time
# (faster start, works offline, no "unauthenticated requests" warning)
ENV HF_HUB_OFFLINE=1

# 3. Application code (copied last: code changes don't invalidate the layers above)
COPY src/ src/

# 4. Run as a normal user, not root (good security practice)
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Docker marks the container "unhealthy" if /health stops answering
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
