# syntax=docker/dockerfile:1

FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip "setuptools>=77" wheel

COPY requirements.lock ./
RUN /opt/venv/bin/pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src

RUN /opt/venv/bin/pip install --no-deps --no-build-isolation . \
    && rm -rf /opt/venv/lib/python3.10/site-packages/pip* \
              /opt/venv/lib/python3.10/site-packages/setuptools* \
              /opt/venv/lib/python3.10/site-packages/_distutils_hack* \
              /opt/venv/lib/python3.10/site-packages/distutils-precedence.pth \
              /opt/venv/lib/python3.10/site-packages/wheel* \
              /opt/venv/bin/pip* \
              /opt/venv/bin/wheel* \
    && find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} +


FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/data/cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/data/cache/huggingface

RUN groupadd --gid 10001 regrag \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/regrag --shell /usr/sbin/nologin regrag

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=regrag:regrag corpus/manifest.json ./corpus/manifest.json

RUN mkdir -p /app/data/index /app/data/cache/huggingface \
    && chown -R regrag:regrag /app/data /app/corpus

USER regrag

RUN python -c "import torch; assert torch.version.cuda is None, torch.__version__; from regrag.serve import verify_startup_environment; info = verify_startup_environment(); assert info['eval_gate_passed'] is True"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-8000}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec regrag serve --host 0.0.0.0 --port \"${PORT:-8000}\""]
