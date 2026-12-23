# syntax=docker/dockerfile:1
# Demo-mode image: `docker compose up` runs `mrp demo` on port 8000.
# Real mode runs natively, where the host's NVML and Ollama are reachable.

ARG PYTHON_IMAGE=python:3.12-slim

# ---- build: dependencies first (cached layer), then the project ----------------------
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY examples ./examples
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---- test: dev dependencies and the test suite (`docker build --target test .`) -------
FROM build AS test
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen
COPY tests ./tests
RUN /app/.venv/bin/pytest -q -p no:cacheprovider

# ---- runtime ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime
ARG MRP_REVISION=""
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin mrp
WORKDIR /app
COPY --from=build /app /app
RUN mkdir -p /app/data && chown mrp:mrp /app/data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MRP_MODE=demo \
    MRP_DATA_DIR=/app/data \
    MRP_BIND=0.0.0.0 \
    MRP_PORT=8000 \
    MRP_REVISION=${MRP_REVISION}
USER mrp
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]
CMD ["mrp", "demo"]
