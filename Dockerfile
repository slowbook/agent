# Backend image: FastAPI + LangGraph agent. The React UI deploys separately
# as a static site (see render.yaml), so it is not included here.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

# Dependencies first so this layer is cached when only app code changes.
# requirements.lock pins every package for Linux (generated from
# requirements.txt with `uv pip compile --python-platform x86_64-manylinux_2_28`).
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

# Bake in the tokenizer langchain-mistralai downloads on first use.
RUN python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('mistralai/Mixtral-8x7B-v0.1')" \
    || echo "Tokenizer pre-download skipped; it will be fetched at runtime."

COPY . .

# Pre-compile bytecode and run as a non-root user.
RUN python -m compileall -q /app \
    && useradd --create-home --uid 1000 app \
    && mkdir -p uploads extracted_images backend-test \
    && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3     CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ['PORT'] + '/health', timeout=4)"

# Shell form so $PORT (set by Render) is expanded.
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT}
