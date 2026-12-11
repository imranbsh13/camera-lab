FROM python:3.12-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
 && rm -rf /var/lib/apt/lists/*

# Install a pinned version of uv
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

# Configure uv
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

WORKDIR /app

# 1) Dependencies only. These files rarely change, so this slow layer stays cached
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# 2) Our own code. These files change often, so they go below the slow layer
COPY README.md ./
COPY src/ ./src/
COPY tests/ ./tests/
RUN uv sync --frozen

# Run the test suite without re-syncing at start-up
CMD ["uv", "run", "--frozen", "--no-sync", "pytest", "-q"]
