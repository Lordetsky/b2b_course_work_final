FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build


RUN apt-get update && apt-get install --no-install-recommends -y \
        build-essential \
        gcc \
    && rm -rf /var/lib/apt/lists/*


COPY pyproject.toml README.md ./
COPY src/ src/


RUN pip install --upgrade pip && \
    pip install --prefix=/install ".[web]"


FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    B2B_ENV=production \
    PORT=8000

RUN groupadd --system --gid 1000 app && \
    useradd --system --gid app --uid 1000 --create-home app

WORKDIR /app

COPY --from=builder /install /usr/local

COPY --chown=app:app src/ src/
COPY --chown=app:app app_backend.py ./
COPY --chown=app:app data/raw/reference data/raw/reference

RUN mkdir -p /app/data/processed /app/logs && \
    chown -R app:app /app/data /app/logs

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()" || exit 1

CMD ["uvicorn", "app_backend:app", "--host", "0.0.0.0", "--port", "8000"]
