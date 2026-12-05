# Reproducible container: pinned base image tag, fully pinned Python deps
# (installed with --no-deps from the lockfile), no network needed at runtime.
FROM python:3.10.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY configs ./configs

# Default: full end-to-end run (datagen -> train -> audit -> checks -> evaluate -> dashboard)
CMD ["python", "-m", "voiceguard", "run", "--workers", "4"]
