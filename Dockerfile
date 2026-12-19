# Web demo container.
#   docker build -t llm-abm .
#   docker run --rm -p 127.0.0.1:8080:8080 llm-abm
# Local access only by default. To expose it, also pass -e DEMO_TOKEN=<random> -e ALLOWED_HOSTS=<hostname>.
# Starts with the LLM core; without a reachable vLLM (VLLM_URL) it falls back to rule-based decisions.
# The road network is downloaded from OSM on first start; mount /app/data/tainan_roads.graphml to skip it.
FROM python:3.12-slim

# Headless runtime libraries for uxsim (matplotlib / PyQt5)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libxkbcommon0 libfontconfig1 libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    MPLBACKEND=Agg \
    PATH="/opt/venv/bin:${PATH}"

RUN useradd -m -u 1000 app && mkdir -p /app /opt/venv && chown app:app /app /opt/venv
WORKDIR /app
USER app

# Dependencies first for layer caching
COPY --chown=app:app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# config.py resolves data/, config/ and the frontend relative to the source tree, so keep the repo layout
COPY --chown=app:app . .
RUN uv sync --frozen --no-dev && mkdir -p /app/output

EXPOSE 8080
CMD ["python", "-m", "uvicorn", "llm_abm_simulator.web.app:app", "--host", "0.0.0.0", "--port", "8080"]
