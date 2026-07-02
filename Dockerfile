# syntax=docker/dockerfile:1
#
# Deep Agent Lab — container image.
#
# Installs the project with uv against the locked dependency set (uv.lock)
# and, by default, serves the FastAPI research API on port 3310. The Typer
# CLI (`deep-agent-lab`) is also on PATH, so the same image can run one-off
# research commands by overriding the default command.

FROM python:3.12-slim-bookworm

# Install uv from its official, public distroless image (no auth required).
COPY --from=ghcr.io/astral-sh/uv:0.11.11 /uv /uvx /bin/

# Reproducible, container-friendly uv behavior:
#   - compile bytecode for faster cold starts
#   - copy (don't symlink) into the venv so it is self-contained
#   - never fetch a managed Python; use the base image interpreter
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# --- Dependency + project layer ---------------------------------------------
# Copy the manifests and source needed to resolve and build the project, then
# install the exact locked set (no dev extras) into /app/.venv.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# --- Runtime files ----------------------------------------------------------
# Sample corpus gives the local-file research path something to read out of
# the box; .env.example documents the required configuration.
COPY sample_corpus ./sample_corpus
COPY .env.example ./.env.example

# Put the project venv first on PATH so both `uvicorn` and the
# `deep-agent-lab` console script resolve without `uv run`.
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 3310

# Default: run the FastAPI research service bound to 0.0.0.0 so it is
# reachable from the host (map with `-p 3310:3310`). Provide credentials at
# run time with `--env-file .env`.
#
# To run the CLI instead, override the command, e.g.:
#   docker run --rm --env-file .env deep-agent-lab \
#     deep-agent-lab research "Summarize the latest LangGraph patterns"
CMD ["uvicorn", "deep_agent_lab.api:app", "--host", "0.0.0.0", "--port", "3310"]
