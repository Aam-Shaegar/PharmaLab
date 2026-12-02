FROM ghcr.io/astral-sh/uv:0.13.12 AS uv
FROM python:3.14.4-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app PATH=/app/.venv/bin:$PATH MPLCONFIGDIR=/tmp/matplotlib XDG_CACHE_HOME=/tmp/cache
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libxrender1 libxext6 libglib2.0-0 libexpat1 libcairo2 fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project --no-editable
COPY src/ src/
COPY configs/ configs/
USER 65532:65532
CMD ["python", "-m", "pharmalab.serving.server"]
